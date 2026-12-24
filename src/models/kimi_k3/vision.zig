//! Kimi-K3.1-Pro Vision Pipeline (`MoonViT-V2` 27-block encoder + `PatchMergerV2` projector).
//! Runs on Rank 0 (`853.3 MiB` BF16 total across shards `00095` and `00096`), with exact
//! `navit_resize_image`, separable Catmull-Rom bicubic resize, post-resize chessboard
//! transparent-background compositing (`square=8`, `white=255`, `gray=180`), bottom-right
//! uint8 zero-padding to multiples of `28`, `(x/255 - 0.5)/0.5` normalization, and 2D RoPE.

const std = @import("std");
const constants = @import("../../constants.zig");
const metal = @import("../../metal.zig");
const safetensors = @import("../../safetensors.zig");
const kernels_mod = @import("../../kernels.zig");
const chat_template = @import("../../chat_template.zig");
const tokenizer_mod = @import("../../tokenizer.zig");
const chat_xtml = @import("chat_xtml.zig");

const Allocator = std.mem.Allocator;
const SafetensorsStore = safetensors.SafetensorsStore;

pub extern "c" fn media_decode_image_rgba(
    src: [*:0]const u8,
    out_rgba_u8: *?[*]u8,
    out_w: *i32,
    out_h: *i32,
    out_has_alpha: *i32,
) i32;
pub extern "c" fn media_free(ptr: ?*anyopaque) void;

pub const PATCH_SIZE: usize = 14;
pub const MERGE_KERNEL: usize = 2;
pub const FACTOR: usize = PATCH_SIZE * MERGE_KERNEL; // 28
pub const IN_PATCH_LIMIT: usize = 65_536;
pub const PATCH_LIMIT_ONE_SIDE: usize = 512;

pub const VT_NUM_BLOCKS: usize = 27;
pub const VT_HIDDEN: u32 = 1024;
pub const VT_QKV_HIDDEN: u32 = 1536; // 12 heads * 128 head_dim
pub const VT_NUM_HEADS: u32 = 12;
pub const VT_HEAD_DIM: u32 = 128;
pub const VT_INTERMEDIATE: u32 = 4096;
pub const VT_PATCH_DIM: u32 = 3 * 14 * 14; // 588
pub const VT_INIT_POS_H: u32 = 64;
pub const VT_INIT_POS_W: u32 = 64;
pub const VT_RMS_EPS: f32 = 0.0078125; // 2^-7 (torch.finfo(bfloat16).eps in MoonViT-V2)

pub const PROJ_MERGED_DIM: u32 = 4096; // 1024 * 2 * 2
pub const PROJ_TEXT_DIM: u32 = 7168;
pub const PROJ_RMS_EPS: f32 = 1e-5;

pub const NavitResize = struct {
    orig_w: usize,
    orig_h: usize,
    new_w: usize,
    new_h: usize,
    pad_w: usize,
    pad_h: usize,
    padded_w: usize,
    padded_h: usize,
    gh: usize,
    gw: usize,
    num_patches: usize,
    num_tokens: usize,
};

/// Exact port of `media_utils.py:navit_resize_image` for `Kimi-K3.1-Pro`.
pub fn navitResizeImage(width: usize, height: usize) NavitResize {
    constants.assertAlways(width > 0 and height > 0, "navitResizeImage requires non-zero image dimensions");
    const w_f: f64 = @floatFromInt(width);
    const h_f: f64 = @floatFromInt(height);
    const wp: f64 = @max(1.0, @as(f64, @floatFromInt(width / PATCH_SIZE)));
    const hp: f64 = @max(1.0, @as(f64, @floatFromInt(height / PATCH_SIZE)));

    const s1 = @sqrt(@as(f64, @floatFromInt(IN_PATCH_LIMIT)) / (wp * hp));
    const max_side_px: f64 = @floatFromInt(PATCH_LIMIT_ONE_SIDE * PATCH_SIZE);
    const s2 = max_side_px / w_f;
    const s3 = max_side_px / h_f;
    const scale = @min(1.0, @min(s1, @min(s2, s3)));

    const max_px_u: usize = PATCH_LIMIT_ONE_SIDE * PATCH_SIZE;
    const new_w = @min(@max(@as(usize, 1), @as(usize, @intFromFloat(@floor(w_f * scale)))), max_px_u);
    const new_h = @min(@max(@as(usize, 1), @as(usize, @intFromFloat(@floor(h_f * scale)))), max_px_u);

    const pad_h = (FACTOR - (new_h % FACTOR)) % FACTOR;
    const pad_w = (FACTOR - (new_w % FACTOR)) % FACTOR;
    const padded_h = new_h + pad_h;
    const padded_w = new_w + pad_w;
    const gh = padded_h / PATCH_SIZE;
    const gw = padded_w / PATCH_SIZE;
    const num_tokens = (padded_h / FACTOR) * (padded_w / FACTOR);

    return .{
        .orig_w = width,
        .orig_h = height,
        .new_w = new_w,
        .new_h = new_h,
        .pad_w = pad_w,
        .pad_h = pad_h,
        .padded_h = padded_h,
        .padded_w = padded_w,
        .gh = gh,
        .gw = gw,
        .num_patches = gh * gw,
        .num_tokens = num_tokens,
    };
}

inline fn cubicFilter(x_in: f64) f64 {
    // PIL Image.Resampling.BICUBIC uses Catmull-Rom spline (a = -0.5)
    const a: f64 = -0.5;
    const x = @abs(x_in);
    if (x < 1.0) {
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    } else if (x < 2.0) {
        return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    }
    return 0.0;
}

const ResampleContrib = struct {
    xmin: usize,
    count: usize,
    weights_off: usize,
};

fn buildBicubicCoeffs(
    allocator: Allocator,
    in_size: usize,
    out_size: usize,
) !struct { contribs: []ResampleContrib, weights: []f32, kmax: usize } {
    const scale: f64 = @as(f64, @floatFromInt(in_size)) / @as(f64, @floatFromInt(out_size));
    const filterscale: f64 = @max(1.0, scale);
    const support: f64 = 2.0 * filterscale;
    const kmax: usize = @as(usize, @intFromFloat(@ceil(support))) * 2 + 1;

    const contribs = try allocator.alloc(ResampleContrib, out_size);
    errdefer allocator.free(contribs);
    const weights = try allocator.alloc(f32, out_size * kmax);
    errdefer allocator.free(weights);

    const inv_fs = 1.0 / filterscale;
    for (0..out_size) |xx| {
        const center = (@as(f64, @floatFromInt(xx)) + 0.5) * scale;
        const ss_i: isize = @intFromFloat(@floor(center - support + 0.5));
        const ee_i: isize = @intFromFloat(@floor(center + support + 0.5));
        const xmin: usize = @intCast(@max(@as(isize, 0), ss_i));
        const xmax: usize = @intCast(@min(@as(isize, @intCast(in_size)), ee_i));
        const cnt = if (xmax > xmin) xmax - xmin else 0;
        const w_off = xx * kmax;
        var sum: f64 = 0.0;
        for (0..cnt) |k| {
            const w = cubicFilter((@as(f64, @floatFromInt(xmin + k)) - center + 0.5) * inv_fs);
            weights[w_off + k] = @floatCast(w);
            sum += w;
        }
        if (sum != 0.0) {
            const inv_sum: f32 = @floatCast(1.0 / sum);
            for (0..cnt) |k| weights[w_off + k] *= inv_sum;
        }
        contribs[xx] = .{ .xmin = xmin, .count = cnt, .weights_off = w_off };
    }
    return .{ .contribs = contribs, .weights = weights, .kmax = kmax };
}

inline fn clampU8Round(v: f32) u8 {
    if (v <= 0.0) return 0;
    if (v >= 255.0) return 255;
    return @intFromFloat(@floor(v + 0.5));
}

/// Separable PIL-compatible bicubic resize on 4-channel RGBA8888, followed by
/// `after_resize` chessboard alpha compositing (`square=8`, `255`/`180`, top-left white).
pub fn resizeBicubicAndCompositeRgb(
    allocator: Allocator,
    src_rgba: [*]const u8,
    src_w: usize,
    src_h: usize,
    has_alpha: bool,
    dst_w: usize,
    dst_h: usize,
) ![]u8 {
    const dst_rgb = try allocator.alloc(u8, dst_w * dst_h * 3);
    errdefer allocator.free(dst_rgb);

    if (src_w == dst_w and src_h == dst_h) {
        for (0..dst_h) |y| {
            for (0..dst_w) |x| {
                const si = (y * src_w + x) * 4;
                const di = (y * dst_w + x) * 3;
                if (!has_alpha or src_rgba[si + 3] == 255) {
                    dst_rgb[di + 0] = src_rgba[si + 0];
                    dst_rgb[di + 1] = src_rgba[si + 1];
                    dst_rgb[di + 2] = src_rgba[si + 2];
                } else {
                    const a_norm: f32 = @as(f32, @floatFromInt(src_rgba[si + 3])) / 255.0;
                    const bg: f32 = if (((y / 8) + (x / 8)) % 2 == 1) 180.0 else 255.0;
                    inline for (0..3) |c| {
                        const fg: f32 = @floatFromInt(src_rgba[si + c]);
                        dst_rgb[di + c] = @intFromFloat(@floor(a_norm * fg + (1.0 - a_norm) * bg));
                    }
                }
            }
        }
        return dst_rgb;
    }

    const ch_cnt: usize = if (has_alpha) 4 else 3;
    const h_cf = try buildBicubicCoeffs(allocator, src_w, dst_w);
    defer {
        allocator.free(h_cf.contribs);
        allocator.free(h_cf.weights);
    }
    const v_cf = try buildBicubicCoeffs(allocator, src_h, dst_h);
    defer {
        allocator.free(v_cf.contribs);
        allocator.free(v_cf.weights);
    }

    // Horizontal pass: [src_h, dst_w, ch_cnt] uint8 (matching PIL two-pass uint8 rounding)
    const horiz = try allocator.alloc(u8, src_h * dst_w * ch_cnt);
    defer allocator.free(horiz);

    for (0..src_h) |y| {
        const src_row = src_rgba + y * src_w * 4;
        const dst_row = horiz.ptr + y * dst_w * ch_cnt;
        for (0..dst_w) |xx| {
            const cb = h_cf.contribs[xx];
            const ws = h_cf.weights[cb.weights_off .. cb.weights_off + cb.count];
            var acc = [4]f32{ 0.0, 0.0, 0.0, 0.0 };
            for (0..cb.count) |k| {
                const w = ws[k];
                const px = src_row + (cb.xmin + k) * 4;
                for (0..ch_cnt) |c| {
                    acc[c] += w * @as(f32, @floatFromInt(px[c]));
                }
            }
            for (0..ch_cnt) |c| {
                dst_row[xx * ch_cnt + c] = clampU8Round(acc[c]);
            }
        }
    }

    // Vertical pass + optional chessboard alpha composite
    for (0..dst_h) |yy| {
        const cb = v_cf.contribs[yy];
        const ws = v_cf.weights[cb.weights_off .. cb.weights_off + cb.count];
        for (0..dst_w) |xx| {
            var acc = [4]f32{ 0.0, 0.0, 0.0, 0.0 };
            for (0..cb.count) |k| {
                const w = ws[k];
                const px = horiz.ptr + ((cb.xmin + k) * dst_w + xx) * ch_cnt;
                for (0..ch_cnt) |c| {
                    acc[c] += w * @as(f32, @floatFromInt(px[c]));
                }
            }
            const di = (yy * dst_w + xx) * 3;
            if (!has_alpha) {
                dst_rgb[di + 0] = clampU8Round(acc[0]);
                dst_rgb[di + 1] = clampU8Round(acc[1]);
                dst_rgb[di + 2] = clampU8Round(acc[2]);
            } else {
                const r8 = clampU8Round(acc[0]);
                const g8 = clampU8Round(acc[1]);
                const b8 = clampU8Round(acc[2]);
                const a8 = clampU8Round(acc[3]);
                if (a8 == 255) {
                    dst_rgb[di + 0] = r8;
                    dst_rgb[di + 1] = g8;
                    dst_rgb[di + 2] = b8;
                } else {
                    const a_norm: f32 = @as(f32, @floatFromInt(a8)) / 255.0;
                    const bg: f32 = if (((yy / 8) + (xx / 8)) % 2 == 1) 180.0 else 255.0;
                    dst_rgb[di + 0] = @intFromFloat(@floor(a_norm * @as(f32, @floatFromInt(r8)) + (1.0 - a_norm) * bg));
                    dst_rgb[di + 1] = @intFromFloat(@floor(a_norm * @as(f32, @floatFromInt(g8)) + (1.0 - a_norm) * bg));
                    dst_rgb[di + 2] = @intFromFloat(@floor(a_norm * @as(f32, @floatFromInt(b8)) + (1.0 - a_norm) * bg));
                }
            }
        }
    }
    return dst_rgb;
}

/// Bottom-right zero-pads uint8 RGB `(new_h, new_w, 3)` to `(padded_h, padded_w, 3)`,
/// normalizes `(px / 255.0 - 0.5) / 0.5`, and patchifies into `[gh * gw, 3 * 14 * 14]` BF16!
pub fn padNormalizeAndPatchifyBf16(
    allocator: Allocator,
    resized_rgb: []const u8,
    nr: NavitResize,
) ![]u16 {
    const out = try allocator.alloc(u16, nr.num_patches * VT_PATCH_DIM);
    errdefer allocator.free(out);

    for (0..nr.gh) |pr| {
        for (0..nr.gw) |pc| {
            const patch_idx = pr * nr.gw + pc;
            const patch_dst = out[patch_idx * VT_PATCH_DIM .. (patch_idx + 1) * VT_PATCH_DIM];
            for (0..PATCH_SIZE) |dy| {
                const y = pr * PATCH_SIZE + dy;
                for (0..PATCH_SIZE) |dx| {
                    const x = pc * PATCH_SIZE + dx;
                    const in_bounds = (y < nr.new_h and x < nr.new_w);
                    inline for (0..3) |c| {
                        const u_val: u8 = if (in_bounds) resized_rgb[(y * nr.new_w + x) * 3 + c] else 0;
                        const norm: f32 = ((@as(f32, @floatFromInt(u_val)) / 255.0) - 0.5) * 2.0;
                        patch_dst[c * (PATCH_SIZE * PATCH_SIZE) + dy * PATCH_SIZE + dx] = kernels_mod.f32ToBf16(norm);
                    }
                }
            }
        }
    }
    return out;
}

// ============================================================================
// GPU Parameter Extern Structs matching metal/kernels_kimi.metal
// ============================================================================

const RmsNormParams = kernels_mod.RmsNormParams;
const GemvParams = kernels_mod.GemvParams;
const GemmNaxParams = kernels_mod.GemmNaxParams;

const MoonVitPosParams = extern struct {
    gh: u32,
    gw: u32,
    D: u32 = VT_HIDDEN,
    init_h: u32 = VT_INIT_POS_H,
    init_w: u32 = VT_INIT_POS_W,
    _pad: u32 = 0,
};

const MoonVitAttnParams = extern struct {
    L: u32,
    gw: u32,
    heads: u32 = VT_NUM_HEADS,
    head_dim: u32 = VT_HEAD_DIM,
    scale: f32 = 0.08838834764831845, // 1 / sqrt(128)
    _pad: u32 = 0,
};

const MoonVitCountParams = extern struct {
    count: u32,
    _pad: u32 = 0,
};

const MoonVitMergeParams = extern struct {
    gh: u32,
    gw: u32,
    D: u32 = VT_HIDDEN,
    _pad: u32 = 0,
};

const K3AddParams = extern struct {
    count: u32,
    _pad: u32 = 0,
};

const VisionBlockOffs = struct {
    norm0: u64,
    wqkv: u64,
    wo: u64,
    norm1: u64,
    fc0: u64,
    fc1: u64,
};

pub const EncodedImage = struct {
    orig_w: usize,
    orig_h: usize,
    num_tokens: usize,
    embeds_bf16: []u16, // [num_tokens * 7168]

    pub fn deinit(self: *EncodedImage, allocator: Allocator) void {
        allocator.free(self.embeds_bf16);
    }
};

pub const KimiVisionEncoder = struct {
    allocator: Allocator,
    ctx: *metal.Context,
    weight_buf: metal.Buffer,
    weight_bytes: usize,

    // Weight GPU addresses
    patch_proj_gpu: u64,
    pos_emb_gpu: u64,
    blocks: [VT_NUM_BLOCKS]VisionBlockOffs,
    final_ln_gpu: u64,
    mm_proj0_gpu: u64,
    mm_proj2_gpu: u64,
    mm_post_norm_gpu: u64,

    // Reusable Metal pipelines & ArgTable
    at: metal.ArgTable,
    p_gemv_bf16: metal.Pipeline,
    p_gemm_nax: metal.Pipeline,
    p_rms_norm: metal.Pipeline,
    p_add_bf16: metal.Pipeline,
    p_add_pos_2d: metal.Pipeline,
    p_rope2d: metal.Pipeline,
    p_full_attn: metal.Pipeline,
    p_gelu_tanh: metal.Pipeline,
    p_gelu_erf: metal.Pipeline,
    p_patch_merge: metal.Pipeline,

    pub fn init(allocator: Allocator, ctx: *metal.Context, store: *const SafetensorsStore) !*KimiVisionEncoder {
        const self = try allocator.create(KimiVisionEncoder);
        errdefer allocator.destroy(self);
        self.allocator = allocator;
        self.ctx = ctx;

        // Compute exact total weight bytes across all 168 vision + mm_projector BF16 tensors (~853.3 MiB)
        var total_bytes: usize = 0;
        var names_arena = std.heap.ArenaAllocator.init(allocator);
        defer names_arena.deinit();
        const na = names_arena.allocator();

        const LoadItem = struct {
            info: safetensors.TensorInfo,
            off: usize,
        };
        var items: std.ArrayList(LoadItem) = .empty;

        const addT = struct {
            fn f(
                st: *const SafetensorsStore,
                al: Allocator,
                list: *std.ArrayList(LoadItem),
                cur: *usize,
                name: []const u8,
            ) !u64 {
                const info = try st.getRequired(name);
                const aligned = std.mem.alignForward(usize, cur.*, 64);
                const nb = info.nbytes();
                try list.append(al, .{ .info = info, .off = aligned });
                cur.* = aligned + nb;
                return @intCast(aligned);
            }
        }.f;

        const patch_proj_off = try addT(store, na, &items, &total_bytes, "vision_tower.patch_embed.proj.weight");
        const pos_emb_off = try addT(store, na, &items, &total_bytes, "vision_tower.patch_embed.pos_emb.weight");

        var blk_offs: [VT_NUM_BLOCKS]VisionBlockOffs = undefined;
        for (0..VT_NUM_BLOCKS) |bi| {
            const pfx = try std.fmt.allocPrint(na, "vision_tower.encoder.blocks.{d}.", .{bi});
            blk_offs[bi] = .{
                .norm0 = try addT(store, na, &items, &total_bytes, try std.fmt.allocPrint(na, "{s}norm0.weight", .{pfx})),
                .wqkv = try addT(store, na, &items, &total_bytes, try std.fmt.allocPrint(na, "{s}wqkv.weight", .{pfx})),
                .wo = try addT(store, na, &items, &total_bytes, try std.fmt.allocPrint(na, "{s}wo.weight", .{pfx})),
                .norm1 = try addT(store, na, &items, &total_bytes, try std.fmt.allocPrint(na, "{s}norm1.weight", .{pfx})),
                .fc0 = try addT(store, na, &items, &total_bytes, try std.fmt.allocPrint(na, "{s}mlp.fc0.weight", .{pfx})),
                .fc1 = try addT(store, na, &items, &total_bytes, try std.fmt.allocPrint(na, "{s}mlp.fc1.weight", .{pfx})),
            };
        }

        const final_ln_off = try addT(store, na, &items, &total_bytes, "vision_tower.encoder.final_layernorm.weight");
        const proj0_off = try addT(store, na, &items, &total_bytes, "mm_projector.proj.0.weight");
        const proj2_off = try addT(store, na, &items, &total_bytes, "mm_projector.proj.2.weight");
        const post_norm_off = try addT(store, na, &items, &total_bytes, "mm_projector.post_norm.weight");

        const alloc_sz = std.mem.alignForward(usize, total_bytes, 16384);
        self.weight_buf = try ctx.allocBuf(alloc_sz);
        errdefer ctx.freeBuf(self.weight_buf);
        self.weight_bytes = alloc_sz;

        const host = self.weight_buf.contents();
        for (items.items) |it| {
            const nb = it.info.nbytes();
            try store.readTensorFull(it.info, host[it.off .. it.off + nb]);
        }

        const base_gpu = self.weight_buf.gpuAddr();
        self.patch_proj_gpu = base_gpu + patch_proj_off;
        self.pos_emb_gpu = base_gpu + pos_emb_off;
        for (0..VT_NUM_BLOCKS) |bi| {
            self.blocks[bi] = .{
                .norm0 = base_gpu + blk_offs[bi].norm0,
                .wqkv = base_gpu + blk_offs[bi].wqkv,
                .wo = base_gpu + blk_offs[bi].wo,
                .norm1 = base_gpu + blk_offs[bi].norm1,
                .fc0 = base_gpu + blk_offs[bi].fc0,
                .fc1 = base_gpu + blk_offs[bi].fc1,
            };
        }
        self.final_ln_gpu = base_gpu + final_ln_off;
        self.mm_proj0_gpu = base_gpu + proj0_off;
        self.mm_proj2_gpu = base_gpu + proj2_off;
        self.mm_post_norm_gpu = base_gpu + post_norm_off;

        self.at = try ctx.argTable(8);
        errdefer self.at.deinit();

        self.p_gemv_bf16 = try ctx.pipeline("gemv_bf16");
        self.p_gemm_nax = try ctx.pipeline("gemm_bf16_nax");
        self.p_rms_norm = try ctx.pipeline("rms_norm_bf16");
        self.p_add_bf16 = try ctx.pipeline("k3_add_bf16");
        self.p_add_pos_2d = try ctx.pipeline("moonvit_add_pos_2d");
        self.p_rope2d = try ctx.pipeline("moonvit_apply_rope2d");
        self.p_full_attn = try ctx.pipeline("moonvit_full_attn");
        self.p_gelu_tanh = try ctx.pipeline("moonvit_gelu_tanh");
        self.p_gelu_erf = try ctx.pipeline("moonvit_gelu_erf");
        self.p_patch_merge = try ctx.pipeline("moonvit_patch_merge_2x2");

        return self;
    }

    pub fn deinit(self: *KimiVisionEncoder) void {
        self.p_gemv_bf16.deinit();
        self.p_gemm_nax.deinit();
        self.p_rms_norm.deinit();
        self.p_add_bf16.deinit();
        self.p_add_pos_2d.deinit();
        self.p_rope2d.deinit();
        self.p_full_attn.deinit();
        self.p_gelu_tanh.deinit();
        self.p_gelu_erf.deinit();
        self.p_patch_merge.deinit();
        self.at.deinit();
        self.ctx.freeBuf(self.weight_buf);
        self.allocator.destroy(self);
    }

    fn encodeMatmulBf16(self: *KimiVisionEncoder, x_gpu: u64, w_gpu: u64, y_gpu: u64, M: u32, N: u32, K: u32) void {
        if (M >= 16) {
            const p = GemmNaxParams{ .M = @intCast(M), .N = @intCast(N), .K = @intCast(K) };
            const p_gpu = self.ctx.pushConstants(GemmNaxParams, &p);
            self.ctx.setPipeline(self.p_gemm_nax);
            self.at.setAddr(0, x_gpu);
            self.at.setAddr(1, w_gpu);
            self.at.setAddr(2, y_gpu);
            self.at.setAddr(3, p_gpu);
            self.ctx.setArgTable(self.at);
            self.ctx.dispatchTg((N + 63) / 64, (M + 63) / 64, 1, 128, 1, 1);
        } else {
            const p = GemvParams{ .M = M, .N = N, .K = K, .group_size = 0 };
            const p_gpu = self.ctx.pushConstants(GemvParams, &p);
            self.ctx.setPipeline(self.p_gemv_bf16);
            self.at.setAddr(0, x_gpu);
            self.at.setAddr(1, w_gpu);
            self.at.setAddr(2, y_gpu);
            self.at.setAddr(3, p_gpu);
            self.ctx.setArgTable(self.at);
            self.ctx.dispatchTg((N + 3) / 4, (M + 7) / 8, 1, 128, 1, 1);
        }
    }

    fn encodeRmsNorm(self: *KimiVisionEncoder, x_gpu: u64, w_gpu: u64, out_gpu: u64, B: u32, D: u32, eps: f32) void {
        const p = RmsNormParams{ .B = B, .D = D, .eps = eps };
        const p_gpu = self.ctx.pushConstants(RmsNormParams, &p);
        self.ctx.setPipeline(self.p_rms_norm);
        self.at.setAddr(0, x_gpu);
        self.at.setAddr(1, w_gpu);
        self.at.setAddr(2, out_gpu);
        self.at.setAddr(3, p_gpu);
        self.ctx.setArgTable(self.at);
        self.ctx.dispatchTg(B, 1, 1, 1024, 1, 1);
    }

    fn encodeAddBf16(self: *KimiVisionEncoder, a_gpu: u64, b_gpu: u64, out_gpu: u64, count: u32) void {
        const p = K3AddParams{ .count = count };
        const p_gpu = self.ctx.pushConstants(K3AddParams, &p);
        self.ctx.setPipeline(self.p_add_bf16);
        self.at.setAddr(0, a_gpu);
        self.at.setAddr(1, b_gpu);
        self.at.setAddr(2, out_gpu);
        self.at.setAddr(3, p_gpu);
        self.ctx.setArgTable(self.at);
        const n4 = (count + 3) / 4;
        self.ctx.dispatchThreads(n4, 1, 1, 256, 1, 1);
    }

    /// Runs `MoonViT-V2` + `PatchMergerV2` on pre-patchified `[gh * gw, 588]` BF16 patches,
    /// returning `[num_tokens * 7168]` BF16 projected vision embeddings.
    pub fn encodePatchesBf16(
        self: *KimiVisionEncoder,
        patches_bf16: []const u16,
        nr: NavitResize,
    ) ![]u16 {
        const L: u32 = @intCast(nr.num_patches);
        const ntok: u32 = @intCast(nr.num_tokens);
        constants.assertEq(usize, patches_bf16.len, nr.num_patches * VT_PATCH_DIM, "patches_bf16 length mismatch");

        // Allocate temporary scratch buffer sized for this image (freed immediately after GPU wait)
        const align64 = struct {
            fn f(cur: *usize, bytes: usize) usize {
                const a = std.mem.alignForward(usize, cur.*, 64);
                cur.* = a + bytes;
                return a;
            }
        }.f;

        var sc_total: usize = 0;
        const off_patches = align64(&sc_total, nr.num_patches * VT_PATCH_DIM * 2);
        const off_x = align64(&sc_total, nr.num_patches * VT_HIDDEN * 2);
        const off_xn = align64(&sc_total, nr.num_patches * VT_HIDDEN * 2);
        const off_qkv = align64(&sc_total, nr.num_patches * (3 * VT_QKV_HIDDEN) * 2);
        const off_q_hm = align64(&sc_total, nr.num_patches * VT_QKV_HIDDEN * 2);
        const off_k_hm = align64(&sc_total, nr.num_patches * VT_QKV_HIDDEN * 2);
        const off_v_hm = align64(&sc_total, nr.num_patches * VT_QKV_HIDDEN * 2);
        const off_attn = align64(&sc_total, nr.num_patches * VT_QKV_HIDDEN * 2);
        const off_mlp = align64(&sc_total, nr.num_patches * VT_INTERMEDIATE * 2);
        const off_tmp = align64(&sc_total, nr.num_patches * VT_HIDDEN * 2);
        const off_merged = align64(&sc_total, nr.num_tokens * PROJ_MERGED_DIM * 2);
        const off_p0 = align64(&sc_total, nr.num_tokens * PROJ_MERGED_DIM * 2);
        const off_p2 = align64(&sc_total, nr.num_tokens * PROJ_TEXT_DIM * 2);
        const off_out = align64(&sc_total, nr.num_tokens * PROJ_TEXT_DIM * 2);

        const sc_buf = try self.ctx.allocBuf(std.mem.alignForward(usize, sc_total, 16384));
        defer self.ctx.freeBuf(sc_buf);
        try self.ctx.commitResidency();

        @memcpy(sc_buf.contents()[off_patches .. off_patches + patches_bf16.len * 2], std.mem.sliceAsBytes(patches_bf16));

        const base = sc_buf.gpuAddr();
        const g_patches = base + off_patches;
        const g_x = base + off_x;
        const g_xn = base + off_xn;
        const g_qkv = base + off_qkv;
        const g_q_hm = base + off_q_hm;
        const g_k_hm = base + off_k_hm;
        const g_v_hm = base + off_v_hm;
        const g_attn = base + off_attn;
        const g_mlp = base + off_mlp;
        const g_tmp = base + off_tmp;
        const g_merged = base + off_merged;
        const g_p0 = base + off_p0;
        const g_p2 = base + off_p2;
        const g_out = base + off_out;

        try self.ctx.cmdBegin();
        try self.ctx.encBegin();

        // 1. patch_embed.proj [L, 588] @ [1024, 588]^T -> g_x [L, 1024] + bilinear pos_emb [64, 64, 1024]
        self.encodeMatmulBf16(g_patches, self.patch_proj_gpu, g_x, L, VT_HIDDEN, VT_PATCH_DIM);
        self.ctx.barrier();
        {
            const pp = MoonVitPosParams{ .gh = @intCast(nr.gh), .gw = @intCast(nr.gw) };
            const pp_gpu = self.ctx.pushConstants(MoonVitPosParams, &pp);
            self.ctx.setPipeline(self.p_add_pos_2d);
            self.at.setAddr(0, g_x);
            self.at.setAddr(1, self.pos_emb_gpu);
            self.at.setAddr(2, pp_gpu);
            self.ctx.setArgTable(self.at);
            self.ctx.dispatchThreads(VT_HIDDEN, L, 1, 256, 1, 1);
        }
        self.ctx.barrier();

        // 2. 27 MoonViT-V2 blocks
        for (0..VT_NUM_BLOCKS) |bi| {
            const bw = self.blocks[bi];

            self.encodeRmsNorm(g_x, bw.norm0, g_xn, L, VT_HIDDEN, VT_RMS_EPS);
            self.ctx.barrier();

            self.encodeMatmulBf16(g_xn, bw.wqkv, g_qkv, L, 3 * VT_QKV_HIDDEN, VT_HIDDEN);
            self.ctx.barrier();

            const ap = MoonVitAttnParams{ .L = L, .gw = @intCast(nr.gw) };
            const ap_gpu = self.ctx.pushConstants(MoonVitAttnParams, &ap);

            self.ctx.setPipeline(self.p_rope2d);
            self.at.setAddr(0, g_qkv);
            self.at.setAddr(1, g_q_hm);
            self.at.setAddr(2, g_k_hm);
            self.at.setAddr(3, g_v_hm);
            self.at.setAddr(4, ap_gpu);
            self.ctx.setArgTable(self.at);
            self.ctx.dispatchThreads(64, VT_NUM_HEADS, L, 64, 1, 1);
            self.ctx.barrier();

            self.ctx.setPipeline(self.p_full_attn);
            self.at.setAddr(0, g_q_hm);
            self.at.setAddr(1, g_k_hm);
            self.at.setAddr(2, g_v_hm);
            self.at.setAddr(3, g_attn);
            self.at.setAddr(4, ap_gpu);
            self.ctx.setArgTable(self.at);
            self.ctx.dispatchTg((L + 63) / 64, VT_NUM_HEADS, 1, 128, 1, 1);
            self.ctx.barrier();

            self.encodeMatmulBf16(g_attn, bw.wo, g_tmp, L, VT_HIDDEN, VT_QKV_HIDDEN);
            self.ctx.barrier();

            self.encodeAddBf16(g_x, g_tmp, g_x, L * VT_HIDDEN);
            self.ctx.barrier();

            self.encodeRmsNorm(g_x, bw.norm1, g_xn, L, VT_HIDDEN, VT_RMS_EPS);
            self.ctx.barrier();

            self.encodeMatmulBf16(g_xn, bw.fc0, g_mlp, L, VT_INTERMEDIATE, VT_HIDDEN);
            self.ctx.barrier();

            {
                const cp = MoonVitCountParams{ .count = L * VT_INTERMEDIATE };
                const cp_gpu = self.ctx.pushConstants(MoonVitCountParams, &cp);
                self.ctx.setPipeline(self.p_gelu_tanh);
                self.at.setAddr(0, g_mlp);
                self.at.setAddr(1, g_mlp);
                self.at.setAddr(2, cp_gpu);
                self.ctx.setArgTable(self.at);
                self.ctx.dispatchThreads(L * VT_INTERMEDIATE, 1, 1, 256, 1, 1);
            }
            self.ctx.barrier();

            self.encodeMatmulBf16(g_mlp, bw.fc1, g_tmp, L, VT_HIDDEN, VT_INTERMEDIATE);
            self.ctx.barrier();

            self.encodeAddBf16(g_x, g_tmp, g_x, L * VT_HIDDEN);
            // Submit per-block on ultra-high-res images (L > 16384) to keep command buffers short and responsive
            if (L > 16384) {
                self.ctx.encEnd();
                try self.ctx.submitAndWaitFast();
                try self.ctx.cmdBegin();
                try self.ctx.encBegin();
            } else {
                self.ctx.barrier();
            }
        }

        // 3. final_layernorm (RMSNorm eps=2^-7) -> 2x2 spatial patch merge -> PatchMergerV2
        self.encodeRmsNorm(g_x, self.final_ln_gpu, g_xn, L, VT_HIDDEN, VT_RMS_EPS);
        self.ctx.barrier();

        {
            const mp = MoonVitMergeParams{ .gh = @intCast(nr.gh), .gw = @intCast(nr.gw) };
            const mp_gpu = self.ctx.pushConstants(MoonVitMergeParams, &mp);
            self.ctx.setPipeline(self.p_patch_merge);
            self.at.setAddr(0, g_xn);
            self.at.setAddr(1, g_merged);
            self.at.setAddr(2, mp_gpu);
            self.ctx.setArgTable(self.at);
            self.ctx.dispatchThreads(PROJ_MERGED_DIM, ntok, 1, 256, 1, 1);
        }
        self.ctx.barrier();

        self.encodeMatmulBf16(g_merged, self.mm_proj0_gpu, g_p0, ntok, PROJ_MERGED_DIM, PROJ_MERGED_DIM);
        self.ctx.barrier();

        {
            const cp = MoonVitCountParams{ .count = ntok * PROJ_MERGED_DIM };
            const cp_gpu = self.ctx.pushConstants(MoonVitCountParams, &cp);
            self.ctx.setPipeline(self.p_gelu_erf);
            self.at.setAddr(0, g_p0);
            self.at.setAddr(1, g_p0);
            self.at.setAddr(2, cp_gpu);
            self.ctx.setArgTable(self.at);
            self.ctx.dispatchThreads(ntok * PROJ_MERGED_DIM, 1, 1, 256, 1, 1);
        }
        self.ctx.barrier();

        self.encodeMatmulBf16(g_p0, self.mm_proj2_gpu, g_p2, ntok, PROJ_TEXT_DIM, PROJ_MERGED_DIM);
        self.ctx.barrier();

        self.encodeRmsNorm(g_p2, self.mm_post_norm_gpu, g_out, ntok, PROJ_TEXT_DIM, PROJ_RMS_EPS);
        self.ctx.encEnd();
        try self.ctx.submitAndWaitFast();

        const out_elems = nr.num_tokens * PROJ_TEXT_DIM;
        const result = try self.allocator.alloc(u16, out_elems);
        const src_bytes = sc_buf.contents()[off_out .. off_out + out_elems * 2];
        @memcpy(std.mem.sliceAsBytes(result), src_bytes);
        return result;
    }

    /// Decodes an image URL / local path / base64 `data:` URI, preprocesses it, and runs `MoonViT-V2` + `PatchMergerV2`.
    pub fn encodeImageSource(self: *KimiVisionEncoder, url_or_path: []const u8) !EncodedImage {
        const src_z = try std.fmt.allocPrintSentinel(self.allocator, "{s}", .{url_or_path}, 0);
        defer self.allocator.free(src_z);

        var rgba_opt: ?[*]u8 = null;
        var w_i: i32 = 0;
        var h_i: i32 = 0;
        var has_alpha_i: i32 = 0;
        const rc = media_decode_image_rgba(src_z.ptr, &rgba_opt, &w_i, &h_i, &has_alpha_i);
        if (rc != 0 or rgba_opt == null or w_i <= 0 or h_i <= 0) {
            return error.ImageDecodeFailed;
        }
        const rgba = rgba_opt.?;
        defer media_free(@ptrCast(rgba));

        const orig_w: usize = @intCast(w_i);
        const orig_h: usize = @intCast(h_i);
        const nr = navitResizeImage(orig_w, orig_h);

        const resized_rgb = try resizeBicubicAndCompositeRgb(
            self.allocator,
            rgba,
            orig_w,
            orig_h,
            has_alpha_i != 0,
            nr.new_w,
            nr.new_h,
        );
        defer self.allocator.free(resized_rgb);

        const patches = try padNormalizeAndPatchifyBf16(self.allocator, resized_rgb, nr);
        defer self.allocator.free(patches);

        const embeds = try self.encodePatchesBf16(patches, nr);
        return .{
            .orig_w = orig_w,
            .orig_h = orig_h,
            .num_tokens = nr.num_tokens,
            .embeds_bf16 = embeds,
        };
    }
};

/// Expands a `KimiRenderedPrompt` (with 0 or more image slots) into exact token IDs plus
/// concatenated `[total_image_tokens * 7168]` BF16 vision embeddings matching every `163605` (`<|media_pad|>`) position!
pub const PreparedKimiInput = struct {
    tokens: []u32,
    image_embeds_bf16: []u16, // [num_image_tokens * 7168] (empty if text-only)
    num_image_tokens: usize,

    pub fn deinit(self: *PreparedKimiInput, allocator: Allocator) void {
        allocator.free(self.tokens);
        if (self.image_embeds_bf16.len > 0) allocator.free(self.image_embeds_bf16);
    }
};

pub fn buildPromptWithEncodedImages(
    allocator: Allocator,
    rp: *const chat_xtml.KimiRenderedPrompt,
    tok: *const tokenizer_mod.Tokenizer,
    images: []const EncodedImage,
) !PreparedKimiInput {
    var toks: std.ArrayList(u32) = .empty;
    errdefer toks.deinit(allocator);

    var total_img_tokens: usize = 0;
    for (images) |im| total_img_tokens += im.num_tokens;

    var img_idx: usize = 0;
    for (rp.segments) |seg| {
        if (!seg.is_image_slot) {
            try tok.encodeSegment(allocator, seg.text, seg.allow_special, &toks);
            continue;
        }
        if (img_idx >= images.len) return error.ImageAttachmentCountMismatch;
        const im = images[img_idx];
        img_idx += 1;

        // `<|media_begin|>image {w}x{h}<|media_content|>{<|media_pad|> * num_tokens}<|media_end|>`
        try toks.append(allocator, chat_xtml.KIMI_MEDIA_BEGIN_ID);
        var hdr_buf: [64]u8 = undefined;
        const hdr = try std.fmt.bufPrint(&hdr_buf, "image {d}x{d}", .{ im.orig_w, im.orig_h });
        try tok.encodeSegment(allocator, hdr, false, &toks);
        try toks.append(allocator, chat_xtml.KIMI_MEDIA_CONTENT_ID);
        try toks.appendNTimes(allocator, chat_xtml.KIMI_MEDIA_PAD_ID, im.num_tokens);
        try toks.append(allocator, chat_xtml.KIMI_MEDIA_END_ID);
    }
    if (img_idx != images.len) return error.ImageAttachmentCountMismatch;

    var cat_embeds: []u16 = &.{};
    if (total_img_tokens > 0) {
        cat_embeds = try allocator.alloc(u16, total_img_tokens * PROJ_TEXT_DIM);
        var cur: usize = 0;
        for (images) |im| {
            const n = im.num_tokens * PROJ_TEXT_DIM;
            @memcpy(cat_embeds[cur .. cur + n], im.embeds_bf16);
            cur += n;
        }
    }

    return .{
        .tokens = try toks.toOwnedSlice(allocator),
        .image_embeds_bf16 = cat_embeds,
        .num_image_tokens = total_img_tokens,
    };
}

test "navitResizeImage matches Python media_utils.py across edge ratios" {
    // 1024x1024 -> scale=1.0 -> pad to 1036x1036 (37*28) -> 37*37 = 1369 tokens
    const r1 = navitResizeImage(1024, 1024);
    try std.testing.expectEqual(@as(usize, 1024), r1.new_w);
    try std.testing.expectEqual(@as(usize, 1024), r1.new_h);
    try std.testing.expectEqual(@as(usize, 12), r1.pad_w);
    try std.testing.expectEqual(@as(usize, 12), r1.pad_h);
    try std.testing.expectEqual(@as(usize, 74), r1.gh);
    try std.testing.expectEqual(@as(usize, 74), r1.gw);
    try std.testing.expectEqual(@as(usize, 1369), r1.num_tokens);

    // Huge 8000x6000 image -> side limit 512*14=7168 & patch limit 65536
    const r2 = navitResizeImage(8000, 6000);
    try std.testing.expect(r2.new_w <= 7168 and r2.new_h <= 7168);
    try std.testing.expectEqual(@as(usize, 0), r2.padded_w % 28);
    try std.testing.expectEqual(@as(usize, 0), r2.padded_h % 28);
    try std.testing.expect(r2.num_patches <= 65536 + 512 * 4);

    // face.jpeg exact geometry vs Python media_utils.py
    const rf = navitResizeImage(8640, 5760);
    try std.testing.expectEqual(@as(usize, 4392), rf.new_w);
    try std.testing.expectEqual(@as(usize, 2928), rf.new_h);
    try std.testing.expectEqual(@as(usize, 4), rf.pad_w);
    try std.testing.expectEqual(@as(usize, 12), rf.pad_h);
    try std.testing.expectEqual(@as(usize, 16485), rf.num_tokens);
}

test "KimiVisionEncoder MoonViT-V2 + PatchMergerV2 numerical parity vs MLX on face.jpeg" {
    const allocator = std.heap.c_allocator;
    const mlib: [:0]const u8 = "zig-out/bin/muse_spark_bf16.metallib";
    var ctx = metal.Context.init(mlib) catch return;
    defer ctx.deinit();

    // Open only shards 00095 and 00096 directly so this unit test runs in ~3 seconds!
    var store = SafetensorsStore{ .allocator = allocator };
    defer store.deinit();
    const s95 = try std.fmt.allocPrintSentinel(allocator, "{s}", .{"models/Kimi-K3.1-Pro/model-00095-of-000096.safetensors"}, 0);
    const s96 = try std.fmt.allocPrintSentinel(allocator, "{s}", .{"models/Kimi-K3.1-Pro/model-00096-of-000096.safetensors"}, 0);
    store.addShard(s95) catch {
        allocator.free(s95);
        allocator.free(s96);
        return;
    };
    store.addShard(s96) catch {
        allocator.free(s96);
        return;
    };

    var enc = try KimiVisionEncoder.init(allocator, &ctx, &store);
    defer enc.deinit();

    var im = try enc.encodeImageSource("tests/fixtures/face.jpeg");
    defer im.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 16485), im.num_tokens);

    // Verify zero NaNs/Infs and healthy L2 norms across ALL 16,485 projected tokens
    for (0..im.num_tokens) |ti| {
        const base = ti * PROJ_TEXT_DIM;
        var norm_sq: f64 = 0.0;
        for (0..PROJ_TEXT_DIM) |d| {
            const v: f64 = kernels_mod.bf16ToF32(im.embeds_bf16[base + d]);
            try std.testing.expect(std.math.isFinite(v));
            norm_sq += v * v;
        }
        try std.testing.expect(norm_sq > 1.0 and norm_sq < 100.0);
    }

    // Compare boundary and interior tokens [0, 1000, 4121, 8242, 12363, 16484] against MLX ground truth
    const CheckRow = struct {
        idx: usize,
        vals: [16]f32,
    };
    const checks = [_]CheckRow{
        .{ .idx = 0, .vals = .{ -0.04199, 0.02625, 0.01422, 0.00345, 0.00117, 0.10547, 0.03687, 0.00250, 0.01660, -0.00958, 0.04712, 0.01685, -0.01544, -0.01129, 0.00848, -0.01459 } },
        .{ .idx = 1000, .vals = .{ -0.03809, 0.04346, -0.01538, -0.00488, 0.01721, 0.10254, 0.05176, 0.00632, 0.01080, -0.00430, 0.04980, 0.03491, -0.03735, 0.00256, -0.01636, 0.00510 } },
        .{ .idx = 4121, .vals = .{ -0.02234, 0.04858, 0.06396, -0.00885, -0.05981, 0.11768, 0.02600, 0.02356, 0.01416, 0.05591, 0.01202, -0.00677, -0.00995, 0.02710, -0.00787, -0.00092 } },
        .{ .idx = 8242, .vals = .{ -0.05005, 0.04980, -0.01282, 0.05151, -0.00830, 0.09961, 0.05005, 0.01398, 0.02747, -0.00867, 0.06592, 0.02112, -0.00989, 0.00181, 0.01196, 0.01178 } },
        .{ .idx = 12363, .vals = .{ -0.02551, -0.00366, 0.02930, -0.01660, -0.03198, 0.08301, 0.07178, 0.01117, 0.02258, 0.06128, 0.02917, 0.00262, -0.03931, 0.02832, 0.00891, 0.03638 } },
        .{ .idx = 16484, .vals = .{ -0.05835, 0.04907, -0.00311, -0.02515, 0.03442, 0.04858, 0.00668, -0.01172, 0.02881, 0.00778, 0.04028, -0.02197, -0.04150, -0.04346, 0.01117, 0.00380 } },
    };
    for (checks) |chk| {
        const off = chk.idx * PROJ_TEXT_DIM;
        var dot: f64 = 0.0;
        var na: f64 = 0.0;
        var nb: f64 = 0.0;
        for (0..16) |i| {
            const a: f64 = kernels_mod.bf16ToF32(im.embeds_bf16[off + i]);
            const b: f64 = chk.vals[i];
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        const cos = dot / (@sqrt(na) * @sqrt(nb));
        try std.testing.expect(cos > 0.985);
    }
}
