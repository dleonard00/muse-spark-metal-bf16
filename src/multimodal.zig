const std = @import("std");
const constants = @import("constants.zig");
const metal = @import("metal.zig");
const arena_mod = @import("arena.zig");
const safetensors = @import("safetensors.zig");
const kernels_mod = @import("kernels.zig");
const chat_template = @import("chat_template.zig");
const tokenizer_mod = @import("tokenizer.zig");

const Allocator = std.mem.Allocator;
const GpuArena = arena_mod.GpuArena;
const GpuSlice = arena_mod.GpuSlice;
const BudgetPlan = arena_mod.BudgetPlan;
const SafetensorsStore = safetensors.SafetensorsStore;

// =============================================================================
// C FFI to native/media_macos.m
// =============================================================================

pub extern "c" fn media_decode_image_rgb(
    src: [*:0]const u8,
    out_rgb_u8: *?[*]u8,
    out_w: *i32,
    out_h: *i32,
) i32;

pub extern "c" fn media_resize_lanczos_rgb(
    src_rgb: [*]const u8,
    src_w: i32,
    src_h: i32,
    dst_w: i32,
    dst_h: i32,
    dst_rgb: [*]u8,
) i32;

pub extern "c" fn media_decode_video_frames(
    src: [*:0]const u8,
    target_fps: f64,
    max_frames: i32,
    out_frames_rgb: *?[*]u8,
    out_num_frames: *i32,
    out_w: *i32,
    out_h: *i32,
    out_timestamps_f64: *?[*]f64,
) i32;

pub extern "c" fn media_decode_audio_24k_mono(
    src: [*:0]const u8,
    out_pcm_f32: *?[*]f32,
    out_num_samples: *usize,
) i32;

pub extern "c" fn media_free(ptr: ?*anyopaque) void;

pub const f32ToBf16 = kernels_mod.f32ToBf16;
pub const bf16ToF32 = kernels_mod.bf16ToF32;

// =============================================================================
// Image / Video / Audio Preprocessing Geometry
// =============================================================================

pub const ResizeTarget = struct {
    target_h: usize,
    target_w: usize,
    token_rows: usize,
    token_cols: usize,
    num_tokens: usize,
};

const GridHW = struct { h: usize, w: usize };

fn leastDistortionFit(
    i_nph: f64,
    i_npw: f64,
    img_h: usize,
    img_w: usize,
    patch_h: usize,
    patch_w: usize,
    min_tokens: usize,
    max_tokens: usize,
) ?GridHW {
    const rows = [2]i64{ @intFromFloat(@floor(i_nph)), @intFromFloat(@ceil(i_nph)) };
    const cols = [2]i64{ @intFromFloat(@floor(i_npw)), @intFromFloat(@ceil(i_npw)) };
    const orig_aspect = @as(f64, @floatFromInt(img_h)) / @as(f64, @floatFromInt(img_w));

    var found = false;
    var best_h: usize = 0;
    var best_w: usize = 0;
    var best_dist: f64 = std.math.inf(f64);

    for (rows) |r_i| {
        for (cols) |c_i| {
            if (r_i <= 0 or c_i <= 0) continue;
            const h: usize = @intCast(r_i);
            const w: usize = @intCast(c_i);
            const prod = h * w;
            if (prod < min_tokens or prod > max_tokens) continue;
            const cand_aspect = (@as(f64, @floatFromInt(h * patch_h))) / (@as(f64, @floatFromInt(w * patch_w)));
            const dist = @abs(cand_aspect - orig_aspect);
            if (!found or dist < best_dist) {
                found = true;
                best_dist = dist;
                best_h = h;
                best_w = w;
            }
        }
    }
    if (!found) return null;
    return .{ .h = best_h, .w = best_w };
}

fn leastDistanceFit(
    i_nph: f64,
    i_npw: f64,
    patch_h: usize,
    patch_w: usize,
    min_tokens: usize,
    max_tokens: usize,
) !GridHW {
    var found = false;
    var best_h: usize = 1;
    var best_w: usize = 1;
    var best_l2: f64 = std.math.inf(f64);

    const ph_f: f64 = @floatFromInt(patch_h);
    const pw_f: f64 = @floatFromInt(patch_w);

    for (1..max_tokens + 1) |nph| {
        const npw_upper = max_tokens / nph;
        const npw_lower = (min_tokens + nph - 1) / nph;
        if (npw_upper < npw_lower) continue;

        const lo_f: f64 = @floatFromInt(npw_lower);
        const hi_f: f64 = @floatFromInt(npw_upper);
        const npw_f = std.math.clamp(i_npw, lo_f, hi_f);

        const dh = (@as(f64, @floatFromInt(nph)) - i_nph) * ph_f;
        const dw = (npw_f - i_npw) * pw_f;
        const l2 = dh * dh + dw * dw;
        if (!found or l2 < best_l2) {
            found = true;
            best_l2 = l2;
            best_h = nph;
            best_w = @intFromFloat(npw_f);
        }
    }
    if (!found) return error.InvalidResizeBounds;
    return .{ .h = best_h, .w = best_w };
}

pub fn findResizeTarget(
    img_h: usize,
    img_w: usize,
    patch_h: usize,
    patch_w: usize,
    min_tokens: usize,
    max_tokens: usize,
) !ResizeTarget {
    constants.assertAlways(img_h > 0 and img_w > 0, "findResizeTarget non-zero image dimensions");
    constants.assertAlways(patch_h > 0 and patch_w > 0, "findResizeTarget non-zero patch dimensions");

    var i_nph = @as(f64, @floatFromInt(img_h)) / @as(f64, @floatFromInt(patch_h));
    var i_npw = @as(f64, @floatFromInt(img_w)) / @as(f64, @floatFromInt(patch_w));
    const ratio = i_npw / i_nph;

    const max_f: f64 = @floatFromInt(max_tokens);
    const min_f: f64 = @floatFromInt(min_tokens);
    if (i_nph * i_npw > max_f) {
        i_nph = @sqrt(max_f / ratio);
        i_npw = i_nph * ratio;
    } else if (i_nph * i_npw < min_f) {
        i_nph = @sqrt(min_f / ratio);
        i_npw = i_nph * ratio;
    }

    const grid = leastDistortionFit(i_nph, i_npw, img_h, img_w, patch_h, patch_w, min_tokens, max_tokens) orelse
        try leastDistanceFit(i_nph, i_npw, patch_h, patch_w, min_tokens, max_tokens);

    return .{
        .target_h = grid.h * patch_h,
        .target_w = grid.w * patch_w,
        .token_rows = grid.h,
        .token_cols = grid.w,
        .num_tokens = grid.h * grid.w,
    };
}

pub fn sampleVideoFrameIndices(
    allocator: Allocator,
    total_frames: usize,
    source_fps: f64,
    target_fps: f64,
    max_frames: usize,
) ![]usize {
    if (total_frames == 0 or max_frames == 0 or !std.math.isFinite(target_fps) or target_fps <= 0.0 or
        !std.math.isFinite(source_fps) or source_fps <= 0.0)
    {
        return error.InvalidVideoSamplingParams;
    }
    const raw_f = @as(f64, @floatFromInt(total_frames)) * target_fps / source_fps;
    var count: usize = @min(@as(usize, @intFromFloat(@max(0.0, raw_f))), @min(max_frames, total_frames));
    const tp = constants.VISION_TEMPORAL_PATCH;
    const min_c = @min(tp, @min(max_frames, total_frames));
    const even_c = (count / tp) * tp;
    count = @max(min_c, even_c);
    if (count == 0) count = 1;

    const indices = try allocator.alloc(usize, count);
    if (count == 1) {
        indices[0] = 0;
    } else {
        const span = @as(f64, @floatFromInt(total_frames - 1));
        const denom = @as(f64, @floatFromInt(count - 1));
        for (0..count) |k| {
            if (k == count - 1) {
                indices[k] = total_frames - 1;
            } else {
                indices[k] = @intFromFloat(span * @as(f64, @floatFromInt(k)) / denom);
            }
        }
    }
    return indices;
}

pub inline fn audioTokenCount(num_samples: usize) usize {
    if (num_samples == 0) return 0;
    return (num_samples + constants.AUDIO_SAMPLES_PER_TOKEN - 1) / constants.AUDIO_SAMPLES_PER_TOKEN;
}

/// Pack two RGB888 frames (or the same frame twice for still images) into Muse Spark's
/// [grid_h * grid_w, 2 * 3 * 14 * 14] BF16 patch matrix with (pixel/255 - 0.5) / 0.5 normalization.
pub fn packTemporalPatchesBf16(
    frame0_rgb: [*]const u8,
    frame1_rgb: [*]const u8,
    width: usize,
    height: usize,
    out_bf16: []u16,
) void {
    const p = constants.VISION_PATCH_SIZE; // 14
    const gh = height / p;
    const gw = width / p;
    const patch_dim = constants.VISION_TEMPORAL_PATCH * 3 * p * p; // 1176
    constants.assertAlways(out_bf16.len >= gh * gw * patch_dim, "packTemporalPatchesBf16 buffer size");

    var lut: [256]u16 = undefined;
    for (0..256) |v| {
        const f: f32 = (@as(f32, @floatFromInt(v)) / 255.0 - 0.5) / 0.5;
        lut[v] = f32ToBf16(f);
    }

    const frames = [2][*]const u8{ frame0_rgb, frame1_rgb };
    for (0..gh) |r| {
        for (0..gw) |c| {
            const patch_base = (r * gw + c) * patch_dim;
            var dst_idx: usize = patch_base;
            for (0..2) |t_idx| {
                const fr = frames[t_idx];
                for (0..3) |ch| {
                    for (0..p) |py| {
                        const img_y = r * p + py;
                        const row_off = (img_y * width + c * p) * 3 + ch;
                        for (0..p) |px| {
                            out_bf16[dst_idx] = lut[fr[row_off + px * 3]];
                            dst_idx += 1;
                        }
                    }
                }
            }
        }
    }
}

// =============================================================================
// Weight Pointer Structs & Rank-0 Safetensors Loader
// =============================================================================

pub const VisionLayerWeights = struct {
    norm1_w: u64 = 0, // [1536] BF16
    norm1_b: u64 = 0, // [1536] BF16
    qkv_w: u64 = 0,
    qkv_b: u64 = 0,
    q_w: u64 = 0, // [1536, 1536] BF16
    q_b: u64 = 0, // [1536] BF16
    k_w: u64 = 0, // [1536, 1536] BF16
    k_b: u64 = 0, // [1536] BF16
    v_w: u64 = 0, // [1536, 1536] BF16
    v_b: u64 = 0, // [1536] BF16
    proj_w: u64 = 0, // [1536, 1536] BF16
    proj_b: u64 = 0, // [1536] BF16
    norm2_w: u64 = 0, // [1536] BF16
    norm2_b: u64 = 0, // [1536] BF16
    fc1_w: u64 = 0, // [8960, 1536] BF16
    fc1_b: u64 = 0, // [8960] BF16
    fc2_w: u64 = 0, // [1536, 8960] BF16
    fc2_b: u64 = 0, // [1536] BF16
};

pub const VisionWeightPtrs = struct {
    patch_embedding_w: u64 = 0, // [1536, 1176] BF16
    position_embedding_table_w: u64 = 0, // [1024, 1536] BF16
    ln_pre_w: u64 = 0, // [1536] BF16
    ln_pre_b: u64 = 0, // [1536] BF16
    layers: [constants.VISION_LAYERS]VisionLayerWeights = @splat(.{}),
    ln_post_w: u64 = 0, // [1536] BF16
    ln_post_b: u64 = 0, // [1536] BF16
    adapter_fc1_w: u64 = 0, // [4096, 6144] BF16 (no bias)
    adapter_fc2_w: u64 = 0, // [4096, 4096] BF16 (no bias)
    vision_projection_w: u64 = 0, // [8192, 4096] BF16 (no bias)
    use_ij_pos_encoding: bool = false,
    rope_interleaved: bool = false,
};

pub const AudioConvBlockWeights = struct {
    conv_w: u64 = 0, // [W, 1, 7] BF16
    conv_b: u64 = 0, // [W] BF16
    norm_w: u64 = 0, // [W] BF16
    fc1_w: u64 = 0, // [4*W, W] BF16
    fc1_b: u64 = 0, // [4*W] BF16
    fc2_w: u64 = 0, // [W, 4*W] BF16
    fc2_b: u64 = 0, // [W] BF16
};

pub const AudioStageWeights = struct {
    patch_proj_w: u64 = 0, // [W, patch_size * in_ch] BF16
    patch_proj_b: u64 = 0, // [W] BF16
    patch_norm_w: u64 = 0, // [W] BF16
    blocks: [2]AudioConvBlockWeights = @splat(.{}),
};

pub const AudioWeightPtrs = struct {
    stages: [constants.AUDIO_STAGES]AudioStageWeights = @splat(.{}),
    norm_w: u64 = 0, // [2048] BF16
    proj_w: u64 = 0, // [8192, 2048] BF16
    proj_b: u64 = 0, // [8192] BF16
    post_proj_norm_w: u64 = 0, // [8192] BF16
};

fn audioStageInDim(stage: usize) usize {
    const in_ch: usize = if (stage == 0) 1 else constants.AUDIO_HIDDEN_SIZES[stage - 1];
    return in_ch * constants.AUDIO_PATCH_SIZES[stage];
}

const MmLoadItem = struct {
    name: []const u8,
    slice: GpuSlice,
};

const MmLoadShared = struct {
    store: *const SafetensorsStore,
    items: []const MmLoadItem,
    next: std.atomic.Value(usize),
    has_err: std.atomic.Value(bool),
};

fn mmLoadWorker(shared: *MmLoadShared) void {
    while (!shared.has_err.load(.acquire)) {
        const idx = shared.next.fetchAdd(1, .acq_rel);
        if (idx >= shared.items.len) break;
        const item = shared.items[idx];
        const info = shared.store.getRequired(item.name) catch {
            shared.has_err.store(true, .release);
            return;
        };
        if (info.nbytes() != item.slice.size) {
            std.debug.print("[multimodal] Tensor {s} byte size mismatch: file={d} expected={d}\n", .{
                item.name, info.nbytes(), item.slice.size,
            });
            shared.has_err.store(true, .release);
            return;
        }
        shared.store.readTensorFull(info, item.slice.asBytes()) catch {
            shared.has_err.store(true, .release);
            return;
        };
    }
}

pub const MultimodalWeights = struct {
    arena: GpuArena,
    vision: VisionWeightPtrs,
    audio: AudioWeightPtrs,

    pub fn load(
        allocator: Allocator,
        ctx: *metal.Context,
        store: *const SafetensorsStore,
        load_threads: usize,
        gpu_first_touch: bool,
    ) !MultimodalWeights {
        const VH = constants.VISION_HIDDEN; // 1536
        const VI = constants.VISION_INTERMEDIATE; // 8960
        const VPATCH = constants.VISION_TEMPORAL_PATCH * 3 * constants.VISION_PATCH_SIZE * constants.VISION_PATCH_SIZE; // 1176
        const VPOS = constants.VISION_POS_GRID * constants.VISION_POS_GRID; // 1024
        const H = constants.HIDDEN_SIZE; // 8192

        var plan = BudgetPlan.init(arena_mod.DEFAULT_SLAB_BYTES);

        // Vision tower + adapter + projection
        plan.reserveDefault(VH * VPATCH * 2); // patch_embedding
        plan.reserveDefault(VPOS * VH * 2); // position_embedding_table
        plan.reserveDefault(VH * 2); // ln_pre.weight
        plan.reserveDefault(VH * 2); // ln_pre.bias
        for (0..constants.VISION_LAYERS) |_| {
            plan.reserveDefault(VH * 2); // norm1.w
            plan.reserveDefault(VH * 2); // norm1.b
            plan.reserveDefault(VH * VH * 2); // q_proj.w
            plan.reserveDefault(VH * 2); // q_proj.b
            plan.reserveDefault(VH * VH * 2); // k_proj.w
            plan.reserveDefault(VH * 2); // k_proj.b
            plan.reserveDefault(VH * VH * 2); // v_proj.w
            plan.reserveDefault(VH * 2); // v_proj.b
            plan.reserveDefault(VH * VH * 2); // proj.w
            plan.reserveDefault(VH * 2); // proj.b
            plan.reserveDefault(VH * 2); // norm2.w
            plan.reserveDefault(VH * 2); // norm2.b
            plan.reserveDefault(VI * VH * 2); // fc1.w
            plan.reserveDefault(VI * 2); // fc1.b
            plan.reserveDefault(VH * VI * 2); // fc2.w
            plan.reserveDefault(VH * 2); // fc2.b
        }
        plan.reserveDefault(VH * 2); // ln_post.w
        plan.reserveDefault(VH * 2); // ln_post.b
        plan.reserveDefault(constants.VISION_ADAPTER_HIDDEN * constants.VISION_OUT_HIDDEN * 2); // adapter.fc1
        plan.reserveDefault(constants.VISION_ADAPTER_HIDDEN * constants.VISION_ADAPTER_HIDDEN * 2); // adapter.fc2
        plan.reserveDefault(H * constants.VISION_ADAPTER_HIDDEN * 2); // vision_projection

        // Audio tower
        for (0..constants.AUDIO_STAGES) |s| {
            const W = constants.AUDIO_HIDDEN_SIZES[s];
            const in_dim = audioStageInDim(s);
            const mlp_inter = W * 4;
            plan.reserveDefault(W * in_dim * 2); // patch_embedder.proj.w
            plan.reserveDefault(W * 2); // patch_embedder.proj.b
            plan.reserveDefault(W * 2); // patch_embedder.norm.w
            for (0..2) |_| {
                plan.reserveDefault(W * constants.AUDIO_CONV_KERNEL * 2); // conv.w [W, 1, 7]
                plan.reserveDefault(W * 2); // conv.b
                plan.reserveDefault(W * 2); // norm.w
                plan.reserveDefault(mlp_inter * W * 2); // fc1.w
                plan.reserveDefault(mlp_inter * 2); // fc1.b
                plan.reserveDefault(W * mlp_inter * 2); // fc2.w
                plan.reserveDefault(W * 2); // fc2.b
            }
        }
        const a_last = constants.AUDIO_HIDDEN_SIZES[constants.AUDIO_STAGES - 1]; // 2048
        plan.reserveDefault(a_last * 2); // norm.w
        plan.reserveDefault(H * a_last * 2); // proj.w
        plan.reserveDefault(H * 2); // proj.b
        plan.reserveDefault(H * 2); // post_proj_norm.w

        var arena = try GpuArena.initFromPlan(ctx, &plan);
        errdefer arena.deinit(ctx);
        try arena.commit(ctx);
        if (gpu_first_touch) {
            try arena.firstTouchStriped(ctx);
        }

        var items: std.ArrayList(MmLoadItem) = .empty;
        defer items.deinit(allocator);
        var owned_names: std.ArrayList([]u8) = .empty;
        defer {
            for (owned_names.items) |s| allocator.free(s);
            owned_names.deinit(allocator);
        }

        const addSlice = struct {
            fn push(
                alloc: Allocator,
                it_list: *std.ArrayList(MmLoadItem),
                nm_list: *std.ArrayList([]u8),
                ar: *GpuArena,
                name: []u8,
                bytes: usize,
            ) !u64 {
                errdefer alloc.free(name);
                try nm_list.append(alloc, name);
                const sl = ar.allocDefault(bytes);
                try it_list.append(alloc, .{ .name = name, .slice = sl });
                return sl.gpu_addr;
            }
        }.push;

        var vw = VisionWeightPtrs{
            .use_ij_pos_encoding = false,
            .rope_interleaved = false,
        };
        vw.patch_embedding_w = try addSlice(allocator, &items, &owned_names, &arena, try allocator.dupe(u8, "model.vision_tower.patch_embedder.patch_embedding.weight"), VH * VPATCH * 2);
        vw.position_embedding_table_w = try addSlice(allocator, &items, &owned_names, &arena, try allocator.dupe(u8, "model.vision_tower.patch_embedder.position_embedding_table.weight"), VPOS * VH * 2);
        vw.ln_pre_w = try addSlice(allocator, &items, &owned_names, &arena, try allocator.dupe(u8, "model.vision_tower.ln_pre.weight"), VH * 2);
        vw.ln_pre_b = try addSlice(allocator, &items, &owned_names, &arena, try allocator.dupe(u8, "model.vision_tower.ln_pre.bias"), VH * 2);

        for (0..constants.VISION_LAYERS) |l| {
            var lw = &vw.layers[l];
            lw.norm1_w = try addSlice(allocator, &items, &owned_names, &arena, try std.fmt.allocPrint(allocator, "model.vision_tower.layers.{d}.norm1.weight", .{l}), VH * 2);
            lw.norm1_b = try addSlice(allocator, &items, &owned_names, &arena, try std.fmt.allocPrint(allocator, "model.vision_tower.layers.{d}.norm1.bias", .{l}), VH * 2);
            lw.q_w = try addSlice(allocator, &items, &owned_names, &arena, try std.fmt.allocPrint(allocator, "model.vision_tower.layers.{d}.attn.q_proj.weight", .{l}), VH * VH * 2);
            lw.q_b = try addSlice(allocator, &items, &owned_names, &arena, try std.fmt.allocPrint(allocator, "model.vision_tower.layers.{d}.attn.q_proj.bias", .{l}), VH * 2);
            lw.k_w = try addSlice(allocator, &items, &owned_names, &arena, try std.fmt.allocPrint(allocator, "model.vision_tower.layers.{d}.attn.k_proj.weight", .{l}), VH * VH * 2);
            lw.k_b = try addSlice(allocator, &items, &owned_names, &arena, try std.fmt.allocPrint(allocator, "model.vision_tower.layers.{d}.attn.k_proj.bias", .{l}), VH * 2);
            lw.v_w = try addSlice(allocator, &items, &owned_names, &arena, try std.fmt.allocPrint(allocator, "model.vision_tower.layers.{d}.attn.v_proj.weight", .{l}), VH * VH * 2);
            lw.v_b = try addSlice(allocator, &items, &owned_names, &arena, try std.fmt.allocPrint(allocator, "model.vision_tower.layers.{d}.attn.v_proj.bias", .{l}), VH * 2);
            lw.proj_w = try addSlice(allocator, &items, &owned_names, &arena, try std.fmt.allocPrint(allocator, "model.vision_tower.layers.{d}.attn.proj.weight", .{l}), VH * VH * 2);
            lw.proj_b = try addSlice(allocator, &items, &owned_names, &arena, try std.fmt.allocPrint(allocator, "model.vision_tower.layers.{d}.attn.proj.bias", .{l}), VH * 2);
            lw.norm2_w = try addSlice(allocator, &items, &owned_names, &arena, try std.fmt.allocPrint(allocator, "model.vision_tower.layers.{d}.norm2.weight", .{l}), VH * 2);
            lw.norm2_b = try addSlice(allocator, &items, &owned_names, &arena, try std.fmt.allocPrint(allocator, "model.vision_tower.layers.{d}.norm2.bias", .{l}), VH * 2);
            lw.fc1_w = try addSlice(allocator, &items, &owned_names, &arena, try std.fmt.allocPrint(allocator, "model.vision_tower.layers.{d}.mlp.fc1.weight", .{l}), VI * VH * 2);
            lw.fc1_b = try addSlice(allocator, &items, &owned_names, &arena, try std.fmt.allocPrint(allocator, "model.vision_tower.layers.{d}.mlp.fc1.bias", .{l}), VI * 2);
            lw.fc2_w = try addSlice(allocator, &items, &owned_names, &arena, try std.fmt.allocPrint(allocator, "model.vision_tower.layers.{d}.mlp.fc2.weight", .{l}), VH * VI * 2);
            lw.fc2_b = try addSlice(allocator, &items, &owned_names, &arena, try std.fmt.allocPrint(allocator, "model.vision_tower.layers.{d}.mlp.fc2.bias", .{l}), VH * 2);
        }

        vw.ln_post_w = try addSlice(allocator, &items, &owned_names, &arena, try allocator.dupe(u8, "model.vision_tower.ln_post.weight"), VH * 2);
        vw.ln_post_b = try addSlice(allocator, &items, &owned_names, &arena, try allocator.dupe(u8, "model.vision_tower.ln_post.bias"), VH * 2);
        vw.adapter_fc1_w = try addSlice(allocator, &items, &owned_names, &arena, try allocator.dupe(u8, "model.vision_adapter.fc1.weight"), constants.VISION_ADAPTER_HIDDEN * constants.VISION_OUT_HIDDEN * 2);
        vw.adapter_fc2_w = try addSlice(allocator, &items, &owned_names, &arena, try allocator.dupe(u8, "model.vision_adapter.fc2.weight"), constants.VISION_ADAPTER_HIDDEN * constants.VISION_ADAPTER_HIDDEN * 2);
        vw.vision_projection_w = try addSlice(allocator, &items, &owned_names, &arena, try allocator.dupe(u8, "model.vision_projection.weight"), H * constants.VISION_ADAPTER_HIDDEN * 2);

        var aw = AudioWeightPtrs{};
        for (0..constants.AUDIO_STAGES) |s| {
            const W = constants.AUDIO_HIDDEN_SIZES[s];
            const in_dim = audioStageInDim(s);
            const mlp_inter = W * 4;
            var st = &aw.stages[s];
            st.patch_proj_w = try addSlice(allocator, &items, &owned_names, &arena, try std.fmt.allocPrint(allocator, "model.audio_tower.layers.{d}.patch_embedder.proj.weight", .{s}), W * in_dim * 2);
            st.patch_proj_b = try addSlice(allocator, &items, &owned_names, &arena, try std.fmt.allocPrint(allocator, "model.audio_tower.layers.{d}.patch_embedder.proj.bias", .{s}), W * 2);
            st.patch_norm_w = try addSlice(allocator, &items, &owned_names, &arena, try std.fmt.allocPrint(allocator, "model.audio_tower.layers.{d}.patch_embedder.norm.weight", .{s}), W * 2);
            for (0..2) |b| {
                var blk = &st.blocks[b];
                blk.conv_w = try addSlice(allocator, &items, &owned_names, &arena, try std.fmt.allocPrint(allocator, "model.audio_tower.layers.{d}.conv_blocks.{d}.conv.weight", .{ s, b }), W * constants.AUDIO_CONV_KERNEL * 2);
                blk.conv_b = try addSlice(allocator, &items, &owned_names, &arena, try std.fmt.allocPrint(allocator, "model.audio_tower.layers.{d}.conv_blocks.{d}.conv.bias", .{ s, b }), W * 2);
                blk.norm_w = try addSlice(allocator, &items, &owned_names, &arena, try std.fmt.allocPrint(allocator, "model.audio_tower.layers.{d}.conv_blocks.{d}.norm.weight", .{ s, b }), W * 2);
                blk.fc1_w = try addSlice(allocator, &items, &owned_names, &arena, try std.fmt.allocPrint(allocator, "model.audio_tower.layers.{d}.conv_blocks.{d}.mlp.fc1.weight", .{ s, b }), mlp_inter * W * 2);
                blk.fc1_b = try addSlice(allocator, &items, &owned_names, &arena, try std.fmt.allocPrint(allocator, "model.audio_tower.layers.{d}.conv_blocks.{d}.mlp.fc1.bias", .{ s, b }), mlp_inter * 2);
                blk.fc2_w = try addSlice(allocator, &items, &owned_names, &arena, try std.fmt.allocPrint(allocator, "model.audio_tower.layers.{d}.conv_blocks.{d}.mlp.fc2.weight", .{ s, b }), W * mlp_inter * 2);
                blk.fc2_b = try addSlice(allocator, &items, &owned_names, &arena, try std.fmt.allocPrint(allocator, "model.audio_tower.layers.{d}.conv_blocks.{d}.mlp.fc2.bias", .{ s, b }), W * 2);
            }
        }
        aw.norm_w = try addSlice(allocator, &items, &owned_names, &arena, try allocator.dupe(u8, "model.audio_tower.norm.weight"), a_last * 2);
        aw.proj_w = try addSlice(allocator, &items, &owned_names, &arena, try allocator.dupe(u8, "model.audio_tower.proj.weight"), H * a_last * 2);
        aw.proj_b = try addSlice(allocator, &items, &owned_names, &arena, try allocator.dupe(u8, "model.audio_tower.proj.bias"), H * 2);
        aw.post_proj_norm_w = try addSlice(allocator, &items, &owned_names, &arena, try allocator.dupe(u8, "model.audio_tower.post_proj_norm.weight"), H * 2);

        var shared = MmLoadShared{
            .store = store,
            .items = items.items,
            .next = std.atomic.Value(usize).init(0),
            .has_err = std.atomic.Value(bool).init(false),
        };
        const n_th = @max(@as(usize, 1), @min(load_threads, 16));
        const threads = try allocator.alloc(std.Thread, n_th);
        defer allocator.free(threads);
        for (0..n_th) |t| {
            threads[t] = try std.Thread.spawn(.{}, mmLoadWorker, .{&shared});
        }
        for (threads) |th| th.join();
        if (shared.has_err.load(.acquire)) {
            return error.MultimodalWeightLoadFailed;
        }

        return .{
            .arena = arena,
            .vision = vw,
            .audio = aw,
        };
    }

    pub fn deinit(self: *MultimodalWeights, ctx: *metal.Context) void {
        self.arena.deinit(ctx);
    }
};

// =============================================================================
// Encoded Media Return Types & Kernel Param Structs
// =============================================================================

pub const EncodedMedia = struct {
    gpu_buf: metal.Buffer, // [num_tokens, 8192] BF16
    num_tokens: usize,

    pub fn deinit(self: EncodedMedia, ctx: *metal.Context) void {
        ctx.freeBuf(self.gpu_buf);
    }
};

pub const EncodedVideo = struct {
    gpu_buf: metal.Buffer, // [num_tokens, 8192] BF16
    num_tokens: usize,
    timestamps: []f64, // [grid_thw[0]] seconds (one per temporal group)
    tokens_per_group: usize,
    grid_thw: [3]usize, // [T, grid_h, grid_w]

    pub fn deinit(self: EncodedVideo, ctx: *metal.Context, allocator: Allocator) void {
        ctx.freeBuf(self.gpu_buf);
        allocator.free(self.timestamps);
    }
};

const VisionPosEmbParams = extern struct {
    grid_h: i32,
    grid_w: i32,
    table_size: i32,
    dim: i32,
    use_ij: u32,
};

const VisionLNParams = extern struct {
    N: i32,
    D: i32,
    eps: f32,
};

const VisionLinearParams = extern struct {
    M: i32,
    N: i32,
    K: i32,
    flags: u32,
    out_stride: i32,
    out_col_offset: i32,
};

const VisionRopeParams = extern struct {
    grid_h: i32,
    grid_w: i32,
    num_heads: i32,
    head_dim: i32,
    q_row_stride: i32,
    k_row_stride: i32,
    theta: f32,
    interleaved: u32,
};

const VisionSdpaParams = extern struct {
    grid_h: i32,
    grid_w: i32,
    num_heads: i32,
    head_dim: i32,
    window_size: i32,
    num_tile_c: i32,
    q_row_stride: i32,
    k_row_stride: i32,
    v_row_stride: i32,
    o_row_stride: i32,
    scale: f32,
};

const VisionShuffleParams = extern struct {
    grid_h: i32,
    grid_w: i32,
    D: i32,
};

const WeightlessRmsParams = extern struct {
    N: i32,
    D: i32,
    eps: f32,
};

const AudioLinearParams = extern struct {
    M: i32,
    N: i32,
    K: i32,
    flags: u32,
};

const AudioRmsParams = extern struct {
    L: i32,
    D: i32,
    eps: f32,
};

const AudioConvParams = extern struct {
    L: i32,
    C: i32,
};

const LINEAR_BIAS: u32 = 1;
const LINEAR_GELU: u32 = 2;
const LINEAR_RESIDUAL: u32 = 4;

inline fn divCeil(a: usize, b: usize) u32 {
    return @intCast((a + b - 1) / b);
}

// =============================================================================
// MultimodalEncoder (Vision, Video, Audio -> [N_tok, 8192] BF16)
// =============================================================================

pub const MultimodalEncoder = struct {
    ctx: *metal.Context,
    at: metal.ArgTable,

    vision_weights: ?VisionWeightPtrs,
    audio_weights: ?AudioWeightPtrs,

    // Vision Metal 4.1 pipelines
    p_vis_pos_emb: ?metal.Pipeline = null,
    p_vis_ln: ?metal.Pipeline = null,
    p_vis_linear: ?metal.Pipeline = null,
    p_vis_linear_v2: ?metal.Pipeline = null,
    p_vis_rope2d: ?metal.Pipeline = null,
    p_vis_sdpa: ?metal.Pipeline = null,
    p_vis_shuffle: ?metal.Pipeline = null,
    p_perception_rms: ?metal.Pipeline = null,
    use_nax_v2: bool = true,

    // Audio Metal 4.1 pipelines
    p_aud_linear: ?metal.Pipeline = null,
    p_aud_rms: ?metal.Pipeline = null,
    p_aud_dwconv: ?metal.Pipeline = null,

    pub fn init(
        ctx: *metal.Context,
        vision_weights: ?VisionWeightPtrs,
        audio_weights: ?AudioWeightPtrs,
    ) !MultimodalEncoder {
        var self = MultimodalEncoder{
            .ctx = ctx,
            .at = try ctx.argTable(8),
            .vision_weights = vision_weights,
            .audio_weights = audio_weights,
        };
        errdefer self.deinit();

        if (vision_weights != null or audio_weights != null) {
            self.p_perception_rms = try ctx.pipeline("weightless_rms_norm_bf16");
        }
        if (vision_weights != null) {
            self.p_vis_pos_emb = try ctx.pipeline("vision_add_pos_emb");
            self.p_vis_ln = try ctx.pipeline("vision_layer_norm");
            self.p_vis_linear = try ctx.pipeline("vision_linear_bias_bf16");
            self.p_vis_linear_v2 = try ctx.pipeline("vision_linear_bias_bf16_v2");
            self.p_vis_rope2d = try ctx.pipeline("vision_rope2d");
            self.p_vis_sdpa = try ctx.pipeline("vision_sdpa_window_or_full");
            self.p_vis_shuffle = try ctx.pipeline("vision_pixel_shuffle_2x2");
        }
        if (audio_weights != null) {
            self.p_aud_linear = try ctx.pipeline("audio_linear_bias_bf16");
            self.p_aud_rms = try ctx.pipeline("audio_rms_norm_bf16");
            self.p_aud_dwconv = try ctx.pipeline("audio_causal_dwconv1d_bf16");
        }
        return self;
    }

    pub fn deinit(self: *MultimodalEncoder) void {
        if (self.p_vis_pos_emb) |p| p.deinit();
        if (self.p_vis_ln) |p| p.deinit();
        if (self.p_vis_linear) |p| p.deinit();
        if (self.p_vis_linear_v2) |p| p.deinit();
        if (self.p_vis_rope2d) |p| p.deinit();
        if (self.p_vis_sdpa) |p| p.deinit();
        if (self.p_vis_shuffle) |p| p.deinit();
        if (self.p_perception_rms) |p| p.deinit();
        if (self.p_aud_linear) |p| p.deinit();
        if (self.p_aud_rms) |p| p.deinit();
        if (self.p_aud_dwconv) |p| p.deinit();
        self.at.deinit();
    }

    fn dispatchVisionLinear(
        self: *MultimodalEncoder,
        a_addr: u64,
        w_addr: u64,
        c_addr: u64,
        bias_addr: u64,
        res_addr: u64,
        M: usize,
        N: usize,
        K: usize,
        flags: u32,
        out_stride: usize,
        out_col_offset: usize,
    ) void {
        const use_v2 = self.use_nax_v2 and M >= 128 and self.p_vis_linear_v2 != null;
        const pipe = if (use_v2) self.p_vis_linear_v2.? else self.p_vis_linear.?;
        const params = VisionLinearParams{
            .M = @intCast(M),
            .N = @intCast(N),
            .K = @intCast(K),
            .flags = flags,
            .out_stride = @intCast(out_stride),
            .out_col_offset = @intCast(out_col_offset),
        };
        const p_addr = self.ctx.pushConstants(VisionLinearParams, &params);
        self.at.setAddr(0, a_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, c_addr);
        self.at.setAddr(3, if (bias_addr != 0) bias_addr else c_addr);
        self.at.setAddr(4, if (res_addr != 0) res_addr else c_addr);
        self.at.setAddr(5, p_addr);
        self.ctx.setPipeline(pipe);
        self.ctx.setArgTable(self.at);
        const tile_m: usize = if (use_v2) 128 else 64;
        self.ctx.dispatchTg(divCeil(N, 64), divCeil(M, tile_m), 1, pipe.simdWidth() * 4, 1, 1);
    }

    fn dispatchVisionLN(
        self: *MultimodalEncoder,
        x_addr: u64,
        w_addr: u64,
        b_addr: u64,
        y_addr: u64,
        N: usize,
        D: usize,
    ) void {
        const pipe = self.p_vis_ln.?;
        const params = VisionLNParams{
            .N = @intCast(N),
            .D = @intCast(D),
            .eps = constants.VISION_LN_EPS,
        };
        const p_addr = self.ctx.pushConstants(VisionLNParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, b_addr);
        self.at.setAddr(3, y_addr);
        self.at.setAddr(4, p_addr);
        self.ctx.setPipeline(pipe);
        self.ctx.setArgTable(self.at);
        self.ctx.dispatchTg(@intCast(N), 1, 1, 256, 1, 1);
    }

    fn dispatchWeightlessRms(
        self: *MultimodalEncoder,
        x_addr: u64,
        y_addr: u64,
        N: usize,
        D: usize,
        eps: f32,
    ) void {
        const pipe = self.p_perception_rms.?;
        const params = WeightlessRmsParams{
            .N = @intCast(N),
            .D = @intCast(D),
            .eps = eps,
        };
        const p_addr = self.ctx.pushConstants(WeightlessRmsParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, y_addr);
        self.at.setAddr(2, p_addr);
        self.ctx.setPipeline(pipe);
        self.ctx.setArgTable(self.at);
        self.ctx.dispatchTg(@intCast(N), 1, 1, 256, 1, 1);
    }

    fn encodeVisionGroupInto(
        self: *MultimodalEncoder,
        patches_gpu_addr: u64,
        grid_h: usize,
        grid_w: usize,
        dst_gpu_addr: u64,
        scratch_h: u64,
        scratch_norm: u64,
        scratch_qkv: u64,
        scratch_attn: u64,
        scratch_mlp: u64,
        scratch_shuf: u64,
        scratch_ad1: u64,
        scratch_ad2: u64,
    ) !void {
        const vw = self.vision_weights orelse return error.VisionWeightsNotLoaded;
        const n_patches = grid_h * grid_w;
        const n_tokens = (grid_h / constants.VISION_MERGE_SIZE) * (grid_w / constants.VISION_MERGE_SIZE);
        const D = constants.VISION_HIDDEN;
        const MLP_D = constants.VISION_INTERMEDIATE;
        const PATCH_DIM = constants.VISION_TEMPORAL_PATCH * 3 * constants.VISION_PATCH_SIZE * constants.VISION_PATCH_SIZE;

        try self.ctx.cmdBegin();
        try self.ctx.encBegin();

        // 1. patch_embedding: [N, 1176] -> [N, 1536]
        self.dispatchVisionLinear(
            patches_gpu_addr,
            vw.patch_embedding_w,
            scratch_h,
            0,
            0,
            n_patches,
            D,
            PATCH_DIM,
            0,
            D,
            0,
        );
        self.ctx.barrier();

        // 2. Bilinear position embedding + add
        {
            const pipe = self.p_vis_pos_emb.?;
            const params = VisionPosEmbParams{
                .grid_h = @intCast(grid_h),
                .grid_w = @intCast(grid_w),
                .table_size = @intCast(constants.VISION_POS_GRID),
                .dim = @intCast(D),
                .use_ij = if (vw.use_ij_pos_encoding) 1 else 0,
            };
            const p_addr = self.ctx.pushConstants(VisionPosEmbParams, &params);
            self.at.setAddr(0, scratch_h);
            self.at.setAddr(1, vw.position_embedding_table_w);
            self.at.setAddr(2, p_addr);
            self.ctx.setPipeline(pipe);
            self.ctx.setArgTable(self.at);
            self.ctx.dispatchThreads(@intCast(D), @intCast(n_patches), 1, 32, 8, 1);
            self.ctx.barrier();
        }

        // 3. ln_pre -> ping-pong h_cur / norm_tmp
        self.dispatchVisionLN(scratch_h, vw.ln_pre_w, vw.ln_pre_b, scratch_norm, n_patches, D);
        self.ctx.barrier();
        var h_cur = scratch_norm;
        var norm_tmp = scratch_h;

        const win_tile: usize = constants.VISION_POS_GRID; // 32
        const need_window_tiles = (grid_h > win_tile) or (grid_w > win_tile);
        const num_tile_r = (grid_h + win_tile - 1) / win_tile;
        const num_tile_c = (grid_w + win_tile - 1) / win_tile;
        const max_win_q: usize = @as(usize, @min(grid_h, win_tile)) * @as(usize, @min(grid_w, win_tile));
        const sdpa_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(constants.VISION_HEAD_DIM)));

        // 4. 50 Vision Transformer layers
        for (0..constants.VISION_LAYERS) |l| {
            const lw = vw.layers[l];
            const is_full = constants.isVisionFullAttentionLayer(l) or !need_window_tiles;

            self.dispatchVisionLN(h_cur, lw.norm1_w, lw.norm1_b, norm_tmp, n_patches, D);
            self.ctx.barrier();

            var q_addr: u64 = undefined;
            var k_addr: u64 = undefined;
            var v_addr: u64 = undefined;
            var qkv_stride: usize = undefined;

            if (lw.qkv_w != 0) {
                self.dispatchVisionLinear(
                    norm_tmp,
                    lw.qkv_w,
                    scratch_qkv,
                    lw.qkv_b,
                    0,
                    n_patches,
                    3 * D,
                    D,
                    LINEAR_BIAS,
                    3 * D,
                    0,
                );
                q_addr = scratch_qkv;
                k_addr = scratch_qkv + D * 2;
                v_addr = scratch_qkv + 2 * D * 2;
                qkv_stride = 3 * D;
            } else {
                const block_bytes = n_patches * D * 2;
                q_addr = scratch_qkv;
                k_addr = scratch_qkv + block_bytes;
                v_addr = scratch_qkv + 2 * block_bytes;
                qkv_stride = D;
                self.dispatchVisionLinear(norm_tmp, lw.q_w, q_addr, lw.q_b, 0, n_patches, D, D, LINEAR_BIAS, D, 0);
                self.dispatchVisionLinear(norm_tmp, lw.k_w, k_addr, lw.k_b, 0, n_patches, D, D, LINEAR_BIAS, D, 0);
                self.dispatchVisionLinear(norm_tmp, lw.v_w, v_addr, lw.v_b, 0, n_patches, D, D, LINEAR_BIAS, D, 0);
            }
            self.ctx.barrier();

            // Axial 2D RoPE on Q and K
            {
                const pipe = self.p_vis_rope2d.?;
                const rp = VisionRopeParams{
                    .grid_h = @intCast(grid_h),
                    .grid_w = @intCast(grid_w),
                    .num_heads = @intCast(constants.VISION_HEADS),
                    .head_dim = @intCast(constants.VISION_HEAD_DIM),
                    .q_row_stride = @intCast(qkv_stride),
                    .k_row_stride = @intCast(qkv_stride),
                    .theta = constants.VISION_ROPE_THETA,
                    .interleaved = if (vw.rope_interleaved) 1 else 0,
                };
                const rp_addr = self.ctx.pushConstants(VisionRopeParams, &rp);
                self.at.setAddr(0, q_addr);
                self.at.setAddr(1, k_addr);
                self.at.setAddr(2, rp_addr);
                self.ctx.setPipeline(pipe);
                self.ctx.setArgTable(self.at);
                const total_pairs = constants.VISION_HEADS * (constants.VISION_HEAD_DIM / 2);
                self.ctx.dispatchThreads(@intCast(total_pairs), @intCast(n_patches), 1, 32, 8, 1);
                self.ctx.barrier();
            }

            // FlashAttention SDPA (full or 32x32 window-tiled)
            {
                const pipe = self.p_vis_sdpa.?;
                const sp = VisionSdpaParams{
                    .grid_h = @intCast(grid_h),
                    .grid_w = @intCast(grid_w),
                    .num_heads = @intCast(constants.VISION_HEADS),
                    .head_dim = @intCast(constants.VISION_HEAD_DIM),
                    .window_size = if (is_full) 0 else @intCast(win_tile),
                    .num_tile_c = if (is_full) 1 else @intCast(num_tile_c),
                    .q_row_stride = @intCast(qkv_stride),
                    .k_row_stride = @intCast(qkv_stride),
                    .v_row_stride = @intCast(qkv_stride),
                    .o_row_stride = @intCast(D),
                    .scale = sdpa_scale,
                };
                const sp_addr = self.ctx.pushConstants(VisionSdpaParams, &sp);
                self.at.setAddr(0, q_addr);
                self.at.setAddr(1, k_addr);
                self.at.setAddr(2, v_addr);
                self.at.setAddr(3, scratch_attn);
                self.at.setAddr(4, sp_addr);
                self.ctx.setPipeline(pipe);
                self.ctx.setArgTable(self.at);
                const max_q = if (is_full) n_patches else max_win_q;
                const n_tiles: u32 = if (is_full) 1 else @intCast(num_tile_r * num_tile_c);
                self.ctx.dispatchTg(divCeil(max_q, 32), @intCast(constants.VISION_HEADS), n_tiles, 128, 1, 1);
                self.ctx.barrier();
            }

            // attn.proj + residual -> norm_tmp (swap)
            self.dispatchVisionLinear(
                scratch_attn,
                lw.proj_w,
                norm_tmp,
                lw.proj_b,
                h_cur,
                n_patches,
                D,
                D,
                LINEAR_BIAS | LINEAR_RESIDUAL,
                D,
                0,
            );
            self.ctx.barrier();
            std.mem.swap(u64, &h_cur, &norm_tmp);

            // norm2 -> norm_tmp
            self.dispatchVisionLN(h_cur, lw.norm2_w, lw.norm2_b, norm_tmp, n_patches, D);
            self.ctx.barrier();

            // mlp.fc1 + bias + GELU -> scratch_mlp
            self.dispatchVisionLinear(
                norm_tmp,
                lw.fc1_w,
                scratch_mlp,
                lw.fc1_b,
                0,
                n_patches,
                MLP_D,
                D,
                LINEAR_BIAS | LINEAR_GELU,
                MLP_D,
                0,
            );
            self.ctx.barrier();

            // mlp.fc2 + bias + residual -> norm_tmp (swap)
            self.dispatchVisionLinear(
                scratch_mlp,
                lw.fc2_w,
                norm_tmp,
                lw.fc2_b,
                h_cur,
                n_patches,
                D,
                MLP_D,
                LINEAR_BIAS | LINEAR_RESIDUAL,
                D,
                0,
            );
            self.ctx.barrier();
            std.mem.swap(u64, &h_cur, &norm_tmp);
        }

        // 5. ln_post -> norm_tmp
        self.dispatchVisionLN(h_cur, vw.ln_post_w, vw.ln_post_b, norm_tmp, n_patches, D);
        self.ctx.barrier();

        // 6. 2x2 pixel shuffle -> scratch_shuf [n_tokens, 6144]
        {
            const pipe = self.p_vis_shuffle.?;
            const shp = VisionShuffleParams{
                .grid_h = @intCast(grid_h),
                .grid_w = @intCast(grid_w),
                .D = @intCast(D),
            };
            const shp_addr = self.ctx.pushConstants(VisionShuffleParams, &shp);
            self.at.setAddr(0, norm_tmp);
            self.at.setAddr(1, scratch_shuf);
            self.at.setAddr(2, shp_addr);
            self.ctx.setPipeline(pipe);
            self.ctx.setArgTable(self.at);
            self.ctx.dispatchThreads(@intCast(constants.VISION_OUT_HIDDEN), @intCast(n_tokens), 1, 32, 8, 1);
            self.ctx.barrier();
        }

        // 7. VisionAdapter: fc1(6144->4096)+GELU -> scratch_ad1, fc2(4096->4096)+GELU -> scratch_ad2
        self.dispatchVisionLinear(
            scratch_shuf,
            vw.adapter_fc1_w,
            scratch_ad1,
            0,
            0,
            n_tokens,
            constants.VISION_ADAPTER_HIDDEN,
            constants.VISION_OUT_HIDDEN,
            LINEAR_GELU,
            constants.VISION_ADAPTER_HIDDEN,
            0,
        );
        self.ctx.barrier();

        self.dispatchVisionLinear(
            scratch_ad1,
            vw.adapter_fc2_w,
            scratch_ad2,
            0,
            0,
            n_tokens,
            constants.VISION_ADAPTER_HIDDEN,
            constants.VISION_ADAPTER_HIDDEN,
            LINEAR_GELU,
            constants.VISION_ADAPTER_HIDDEN,
            0,
        );
        self.ctx.barrier();

        // 8. vision_projection (4096->8192) -> scratch_mlp
        self.dispatchVisionLinear(
            scratch_ad2,
            vw.vision_projection_w,
            scratch_mlp,
            0,
            0,
            n_tokens,
            constants.HIDDEN_SIZE,
            constants.VISION_ADAPTER_HIDDEN,
            0,
            constants.HIDDEN_SIZE,
            0,
        );
        self.ctx.barrier();

        // 9. perception_emb_norm (WeightlessRMSNorm, eps=1e-5) -> dst_gpu_addr
        self.dispatchWeightlessRms(scratch_mlp, dst_gpu_addr, n_tokens, constants.HIDDEN_SIZE, constants.RMS_NORM_EPS);

        self.ctx.encEnd();
        try self.ctx.submitAndWaitFast();
    }

    fn encodeVisionGroupIntoAsync(
        self: *MultimodalEncoder,
        patches_gpu_addr: u64,
        grid_h: usize,
        grid_w: usize,
        dst_gpu_addr: u64,
        scratch_h: u64,
        scratch_norm: u64,
        scratch_qkv: u64,
        scratch_attn: u64,
        scratch_mlp: u64,
        scratch_shuf: u64,
        scratch_ad1: u64,
        scratch_ad2: u64,
    ) !u64 {
        const vw = self.vision_weights orelse return error.VisionWeightsNotLoaded;
        const n_patches = grid_h * grid_w;
        const n_tokens = (grid_h / constants.VISION_MERGE_SIZE) * (grid_w / constants.VISION_MERGE_SIZE);
        const D = constants.VISION_HIDDEN;
        const MLP_D = constants.VISION_INTERMEDIATE;
        const PATCH_DIM = constants.VISION_TEMPORAL_PATCH * 3 * constants.VISION_PATCH_SIZE * constants.VISION_PATCH_SIZE;

        try self.ctx.cmdBegin();
        try self.ctx.encBegin();

        self.dispatchVisionLinear(patches_gpu_addr, vw.patch_embedding_w, scratch_h, 0, 0, n_patches, D, PATCH_DIM, 0, D, 0);
        self.ctx.barrier();

        {
            const pipe = self.p_vis_pos_emb.?;
            const params = VisionPosEmbParams{
                .grid_h = @intCast(grid_h),
                .grid_w = @intCast(grid_w),
                .table_size = @intCast(constants.VISION_POS_GRID),
                .dim = @intCast(D),
                .use_ij = if (vw.use_ij_pos_encoding) 1 else 0,
            };
            const p_addr = self.ctx.pushConstants(VisionPosEmbParams, &params);
            self.at.setAddr(0, scratch_h);
            self.at.setAddr(1, vw.position_embedding_table_w);
            self.at.setAddr(2, p_addr);
            self.ctx.setPipeline(pipe);
            self.ctx.setArgTable(self.at);
            self.ctx.dispatchThreads(@intCast(D), @intCast(n_patches), 1, 32, 8, 1);
            self.ctx.barrier();
        }

        self.dispatchVisionLN(scratch_h, vw.ln_pre_w, vw.ln_pre_b, scratch_norm, n_patches, D);
        self.ctx.barrier();
        var h_cur = scratch_norm;
        var norm_tmp = scratch_h;

        const win_tile: usize = constants.VISION_POS_GRID;
        const need_window_tiles = (grid_h > win_tile) or (grid_w > win_tile);
        const num_tile_r = (grid_h + win_tile - 1) / win_tile;
        const num_tile_c = (grid_w + win_tile - 1) / win_tile;
        const max_win_q: usize = @as(usize, @min(grid_h, win_tile)) * @as(usize, @min(grid_w, win_tile));
        const sdpa_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(constants.VISION_HEAD_DIM)));

        for (0..constants.VISION_LAYERS) |l| {
            const lw = vw.layers[l];
            const is_full = constants.isVisionFullAttentionLayer(l) or !need_window_tiles;

            self.dispatchVisionLN(h_cur, lw.norm1_w, lw.norm1_b, norm_tmp, n_patches, D);
            self.ctx.barrier();

            var q_addr: u64 = undefined;
            var k_addr: u64 = undefined;
            var v_addr: u64 = undefined;
            var qkv_stride: usize = undefined;
            if (lw.qkv_w != 0) {
                self.dispatchVisionLinear(norm_tmp, lw.qkv_w, scratch_qkv, lw.qkv_b, 0, n_patches, 3 * D, D, LINEAR_BIAS, 3 * D, 0);
                q_addr = scratch_qkv;
                k_addr = scratch_qkv + D * 2;
                v_addr = scratch_qkv + 2 * D * 2;
                qkv_stride = 3 * D;
            } else {
                const block_bytes = n_patches * D * 2;
                q_addr = scratch_qkv;
                k_addr = scratch_qkv + block_bytes;
                v_addr = scratch_qkv + 2 * block_bytes;
                qkv_stride = D;
                self.dispatchVisionLinear(norm_tmp, lw.q_w, q_addr, lw.q_b, 0, n_patches, D, D, LINEAR_BIAS, D, 0);
                self.dispatchVisionLinear(norm_tmp, lw.k_w, k_addr, lw.k_b, 0, n_patches, D, D, LINEAR_BIAS, D, 0);
                self.dispatchVisionLinear(norm_tmp, lw.v_w, v_addr, lw.v_b, 0, n_patches, D, D, LINEAR_BIAS, D, 0);
            }
            self.ctx.barrier();

            {
                const pipe = self.p_vis_rope2d.?;
                const rp = VisionRopeParams{
                    .grid_h = @intCast(grid_h),
                    .grid_w = @intCast(grid_w),
                    .num_heads = @intCast(constants.VISION_HEADS),
                    .head_dim = @intCast(constants.VISION_HEAD_DIM),
                    .q_row_stride = @intCast(qkv_stride),
                    .k_row_stride = @intCast(qkv_stride),
                    .theta = constants.VISION_ROPE_THETA,
                    .interleaved = if (vw.rope_interleaved) 1 else 0,
                };
                const rp_addr = self.ctx.pushConstants(VisionRopeParams, &rp);
                self.at.setAddr(0, q_addr);
                self.at.setAddr(1, k_addr);
                self.at.setAddr(2, rp_addr);
                self.ctx.setPipeline(pipe);
                self.ctx.setArgTable(self.at);
                const total_pairs = constants.VISION_HEADS * (constants.VISION_HEAD_DIM / 2);
                self.ctx.dispatchThreads(@intCast(total_pairs), @intCast(n_patches), 1, 32, 8, 1);
                self.ctx.barrier();
            }

            {
                const pipe = self.p_vis_sdpa.?;
                const sp = VisionSdpaParams{
                    .grid_h = @intCast(grid_h),
                    .grid_w = @intCast(grid_w),
                    .num_heads = @intCast(constants.VISION_HEADS),
                    .head_dim = @intCast(constants.VISION_HEAD_DIM),
                    .window_size = if (is_full) 0 else @intCast(win_tile),
                    .num_tile_c = if (is_full) 1 else @intCast(num_tile_c),
                    .q_row_stride = @intCast(qkv_stride),
                    .k_row_stride = @intCast(qkv_stride),
                    .v_row_stride = @intCast(qkv_stride),
                    .o_row_stride = @intCast(D),
                    .scale = sdpa_scale,
                };
                const sp_addr = self.ctx.pushConstants(VisionSdpaParams, &sp);
                self.at.setAddr(0, q_addr);
                self.at.setAddr(1, k_addr);
                self.at.setAddr(2, v_addr);
                self.at.setAddr(3, scratch_attn);
                self.at.setAddr(4, sp_addr);
                self.ctx.setPipeline(pipe);
                self.ctx.setArgTable(self.at);
                const max_q = if (is_full) n_patches else max_win_q;
                const n_tiles: u32 = if (is_full) 1 else @intCast(num_tile_r * num_tile_c);
                self.ctx.dispatchTg(divCeil(max_q, 32), @intCast(constants.VISION_HEADS), n_tiles, 128, 1, 1);
                self.ctx.barrier();
            }

            self.dispatchVisionLinear(scratch_attn, lw.proj_w, norm_tmp, lw.proj_b, h_cur, n_patches, D, D, LINEAR_BIAS | LINEAR_RESIDUAL, D, 0);
            self.ctx.barrier();
            std.mem.swap(u64, &h_cur, &norm_tmp);

            self.dispatchVisionLN(h_cur, lw.norm2_w, lw.norm2_b, norm_tmp, n_patches, D);
            self.ctx.barrier();

            self.dispatchVisionLinear(norm_tmp, lw.fc1_w, scratch_mlp, lw.fc1_b, 0, n_patches, MLP_D, D, LINEAR_BIAS | LINEAR_GELU, MLP_D, 0);
            self.ctx.barrier();

            self.dispatchVisionLinear(scratch_mlp, lw.fc2_w, norm_tmp, lw.fc2_b, h_cur, n_patches, D, MLP_D, LINEAR_BIAS | LINEAR_RESIDUAL, D, 0);
            self.ctx.barrier();
            std.mem.swap(u64, &h_cur, &norm_tmp);
        }

        self.dispatchVisionLN(h_cur, vw.ln_post_w, vw.ln_post_b, norm_tmp, n_patches, D);
        self.ctx.barrier();

        {
            const pipe = self.p_vis_shuffle.?;
            const shp = VisionShuffleParams{
                .grid_h = @intCast(grid_h),
                .grid_w = @intCast(grid_w),
                .D = @intCast(D),
            };
            const shp_addr = self.ctx.pushConstants(VisionShuffleParams, &shp);
            self.at.setAddr(0, norm_tmp);
            self.at.setAddr(1, scratch_shuf);
            self.at.setAddr(2, shp_addr);
            self.ctx.setPipeline(pipe);
            self.ctx.setArgTable(self.at);
            self.ctx.dispatchThreads(@intCast(constants.VISION_OUT_HIDDEN), @intCast(n_tokens), 1, 32, 8, 1);
            self.ctx.barrier();
        }

        self.dispatchVisionLinear(scratch_shuf, vw.adapter_fc1_w, scratch_ad1, 0, 0, n_tokens, constants.VISION_ADAPTER_HIDDEN, constants.VISION_OUT_HIDDEN, LINEAR_GELU, constants.VISION_ADAPTER_HIDDEN, 0);
        self.ctx.barrier();
        self.dispatchVisionLinear(scratch_ad1, vw.adapter_fc2_w, scratch_ad2, 0, 0, n_tokens, constants.VISION_ADAPTER_HIDDEN, constants.VISION_ADAPTER_HIDDEN, LINEAR_GELU, constants.VISION_ADAPTER_HIDDEN, 0);
        self.ctx.barrier();
        self.dispatchVisionLinear(scratch_ad2, vw.vision_projection_w, scratch_mlp, 0, 0, n_tokens, constants.HIDDEN_SIZE, constants.VISION_ADAPTER_HIDDEN, 0, constants.HIDDEN_SIZE, 0);
        self.ctx.barrier();
        self.dispatchWeightlessRms(scratch_mlp, dst_gpu_addr, n_tokens, constants.HIDDEN_SIZE, constants.RMS_NORM_EPS);

        self.ctx.encEnd();
        return self.ctx.submitAsync();
    }

    pub fn encodeVisionPatches(
        self: *MultimodalEncoder,
        patches_bf16: []const u16,
        grid_h: usize,
        grid_w: usize,
    ) !EncodedMedia {
        constants.assertAlways(grid_h % constants.VISION_MERGE_SIZE == 0 and grid_w % constants.VISION_MERGE_SIZE == 0, "vision grid divisible by merge_size");
        const n_patches = grid_h * grid_w;
        const n_tokens = (grid_h / constants.VISION_MERGE_SIZE) * (grid_w / constants.VISION_MERGE_SIZE);
        const patch_dim = constants.VISION_TEMPORAL_PATCH * 3 * constants.VISION_PATCH_SIZE * constants.VISION_PATCH_SIZE;
        constants.assertAlways(patches_bf16.len == n_patches * patch_dim, "patches_bf16 exact length");

        const D = constants.VISION_HIDDEN;
        const MLP_D = constants.VISION_INTERMEDIATE;

        const patch_buf = try self.ctx.allocBuf(n_patches * patch_dim * 2);
        defer self.ctx.freeBuf(patch_buf);
        @memcpy(patch_buf.slice(u16)[0..patches_bf16.len], patches_bf16);

        const b_h = try self.ctx.allocBuf(n_patches * D * 2);
        defer self.ctx.freeBuf(b_h);
        const b_norm = try self.ctx.allocBuf(n_patches * D * 2);
        defer self.ctx.freeBuf(b_norm);
        const b_qkv = try self.ctx.allocBuf(n_patches * 3 * D * 2);
        defer self.ctx.freeBuf(b_qkv);
        const b_attn = try self.ctx.allocBuf(n_patches * D * 2);
        defer self.ctx.freeBuf(b_attn);
        const b_mlp = try self.ctx.allocBuf(@max(n_patches * MLP_D, n_tokens * constants.HIDDEN_SIZE) * 2);
        defer self.ctx.freeBuf(b_mlp);
        const b_shuf = try self.ctx.allocBuf(n_tokens * constants.VISION_OUT_HIDDEN * 2);
        defer self.ctx.freeBuf(b_shuf);
        const b_ad1 = try self.ctx.allocBuf(n_tokens * constants.VISION_ADAPTER_HIDDEN * 2);
        defer self.ctx.freeBuf(b_ad1);
        const b_ad2 = try self.ctx.allocBuf(n_tokens * constants.VISION_ADAPTER_HIDDEN * 2);
        defer self.ctx.freeBuf(b_ad2);

        const out_buf = try self.ctx.allocBuf(n_tokens * constants.HIDDEN_SIZE * 2);
        errdefer self.ctx.freeBuf(out_buf);
        try self.ctx.commitResidency();

        try self.encodeVisionGroupInto(
            patch_buf.gpuAddr(),
            grid_h,
            grid_w,
            out_buf.gpuAddr(),
            b_h.gpuAddr(),
            b_norm.gpuAddr(),
            b_qkv.gpuAddr(),
            b_attn.gpuAddr(),
            b_mlp.gpuAddr(),
            b_shuf.gpuAddr(),
            b_ad1.gpuAddr(),
            b_ad2.gpuAddr(),
        );
        return .{ .gpu_buf = out_buf, .num_tokens = n_tokens };
    }

    pub fn encodeImagePixels(
        self: *MultimodalEncoder,
        allocator: Allocator,
        rgb_u8: []const u8,
        width: usize,
        height: usize,
    ) !EncodedMedia {
        const token_patch = constants.VISION_PATCH_SIZE * constants.VISION_MERGE_SIZE; // 28
        const tgt = try findResizeTarget(height, width, token_patch, token_patch, 1, constants.MAX_IMAGE_TOKENS);

        const resized = try allocator.alloc(u8, tgt.target_h * tgt.target_w * 3);
        defer allocator.free(resized);
        if (media_resize_lanczos_rgb(
            rgb_u8.ptr,
            @intCast(width),
            @intCast(height),
            @intCast(tgt.target_w),
            @intCast(tgt.target_h),
            resized.ptr,
        ) != 0) {
            return error.ImageResizeFailed;
        }

        const grid_h = tgt.target_h / constants.VISION_PATCH_SIZE;
        const grid_w = tgt.target_w / constants.VISION_PATCH_SIZE;
        const patch_dim = constants.VISION_TEMPORAL_PATCH * 3 * constants.VISION_PATCH_SIZE * constants.VISION_PATCH_SIZE;
        const patches = try allocator.alloc(u16, grid_h * grid_w * patch_dim);
        defer allocator.free(patches);
        packTemporalPatchesBf16(resized.ptr, resized.ptr, tgt.target_w, tgt.target_h, patches);

        return self.encodeVisionPatches(patches, grid_h, grid_w);
    }

    pub fn encodeImage(
        self: *MultimodalEncoder,
        allocator: Allocator,
        src: [:0]const u8,
    ) !EncodedMedia {
        var rgb_ptr: ?[*]u8 = null;
        var w: i32 = 0;
        var h: i32 = 0;
        if (media_decode_image_rgb(src.ptr, &rgb_ptr, &w, &h) != 0 or rgb_ptr == null or w <= 0 or h <= 0) {
            return error.ImageDecodeFailed;
        }
        defer media_free(rgb_ptr);
        const uw: usize = @intCast(w);
        const uh: usize = @intCast(h);
        return self.encodeImagePixels(allocator, rgb_ptr.?[0 .. uw * uh * 3], uw, uh);
    }

    pub fn encodeVideo(
        self: *MultimodalEncoder,
        allocator: Allocator,
        src: [:0]const u8,
        fps: f64,
    ) !EncodedVideo {
        var frames_ptr: ?[*]u8 = null;
        var ts_ptr: ?[*]f64 = null;
        var num_frames_i: i32 = 0;
        var w_i: i32 = 0;
        var h_i: i32 = 0;

        if (media_decode_video_frames(
            src.ptr,
            fps,
            @intCast(constants.MAX_VIDEO_FRAMES),
            &frames_ptr,
            &num_frames_i,
            &w_i,
            &h_i,
            &ts_ptr,
        ) != 0 or frames_ptr == null or ts_ptr == null or num_frames_i <= 0 or w_i <= 0 or h_i <= 0) {
            return error.VideoDecodeFailed;
        }
        defer media_free(frames_ptr);
        defer media_free(ts_ptr);

        const num_frames: usize = @intCast(num_frames_i);
        const src_w: usize = @intCast(w_i);
        const src_h: usize = @intCast(h_i);
        const src_frame_bytes = src_w * src_h * 3;

        const token_patch = constants.VISION_PATCH_SIZE * constants.VISION_MERGE_SIZE; // 28
        const tgt = try findResizeTarget(src_h, src_w, token_patch, token_patch, 1, constants.MAX_VIDEO_FRAME_TOKENS);
        const dst_frame_bytes = tgt.target_h * tgt.target_w * 3;
        const grid_h = tgt.target_h / constants.VISION_PATCH_SIZE;
        const grid_w = tgt.target_w / constants.VISION_PATCH_SIZE;
        const n_patches = grid_h * grid_w;
        const tokens_per_group = tgt.num_tokens;

        const tp = constants.VISION_TEMPORAL_PATCH; // 2
        const grid_t = (num_frames + tp - 1) / tp;
        const total_tokens = grid_t * tokens_per_group;

        const group_ts = try allocator.alloc(f64, grid_t);
        errdefer allocator.free(group_ts);
        for (0..grid_t) |g| {
            group_ts[g] = ts_ptr.?[g * tp];
        }

        const rf0 = try allocator.alloc(u8, dst_frame_bytes);
        defer allocator.free(rf0);
        const rf1 = try allocator.alloc(u8, dst_frame_bytes);
        defer allocator.free(rf1);

        const D = constants.VISION_HIDDEN;
        const MLP_D = constants.VISION_INTERMEDIATE;
        const patch_dim = tp * 3 * constants.VISION_PATCH_SIZE * constants.VISION_PATCH_SIZE;

        const patch_buf0 = try self.ctx.allocBuf(n_patches * patch_dim * 2);
        defer self.ctx.freeBuf(patch_buf0);
        const patch_buf1 = try self.ctx.allocBuf(n_patches * patch_dim * 2);
        defer self.ctx.freeBuf(patch_buf1);
        const patch_bufs = [2]metal.Buffer{ patch_buf0, patch_buf1 };
        const b_h = try self.ctx.allocBuf(n_patches * D * 2);
        defer self.ctx.freeBuf(b_h);
        const b_norm = try self.ctx.allocBuf(n_patches * D * 2);
        defer self.ctx.freeBuf(b_norm);
        const b_qkv = try self.ctx.allocBuf(n_patches * 3 * D * 2);
        defer self.ctx.freeBuf(b_qkv);
        const b_attn = try self.ctx.allocBuf(n_patches * D * 2);
        defer self.ctx.freeBuf(b_attn);
        const b_mlp = try self.ctx.allocBuf(@max(n_patches * MLP_D, tokens_per_group * constants.HIDDEN_SIZE) * 2);
        defer self.ctx.freeBuf(b_mlp);
        const b_shuf = try self.ctx.allocBuf(tokens_per_group * constants.VISION_OUT_HIDDEN * 2);
        defer self.ctx.freeBuf(b_shuf);
        const b_ad1 = try self.ctx.allocBuf(tokens_per_group * constants.VISION_ADAPTER_HIDDEN * 2);
        defer self.ctx.freeBuf(b_ad1);
        const b_ad2 = try self.ctx.allocBuf(tokens_per_group * constants.VISION_ADAPTER_HIDDEN * 2);
        defer self.ctx.freeBuf(b_ad2);

        const out_buf = try self.ctx.allocBuf(total_tokens * constants.HIDDEN_SIZE * 2);
        errdefer self.ctx.freeBuf(out_buf);
        try self.ctx.commitResidency();

        // Move 37 R6: Double-buffered CPU Lanczos resize + patch-pack overlapped with Async GPU ViT!
        const group_out_bytes = tokens_per_group * constants.HIDDEN_SIZE * 2;
        var prev_ticket: u64 = 0;
        for (0..grid_t) |g| {
            const idx0 = g * tp;
            const idx1 = @min(idx0 + 1, num_frames - 1);
            const src0 = frames_ptr.? + idx0 * src_frame_bytes;
            const src1 = frames_ptr.? + idx1 * src_frame_bytes;

            if (media_resize_lanczos_rgb(src0, w_i, h_i, @intCast(tgt.target_w), @intCast(tgt.target_h), rf0.ptr) != 0) {
                if (prev_ticket != 0) _ = self.ctx.waitTicket(prev_ticket) catch {};
                return error.VideoResizeFailed;
            }
            if (idx1 == idx0) {
                @memcpy(rf1, rf0);
            } else if (media_resize_lanczos_rgb(src1, w_i, h_i, @intCast(tgt.target_w), @intCast(tgt.target_h), rf1.ptr) != 0) {
                if (prev_ticket != 0) _ = self.ctx.waitTicket(prev_ticket) catch {};
                return error.VideoResizeFailed;
            }

            const pbuf = patch_bufs[g & 1];
            packTemporalPatchesBf16(rf0.ptr, rf1.ptr, tgt.target_w, tgt.target_h, pbuf.slice(u16)[0 .. n_patches * patch_dim]);

            if (prev_ticket != 0) {
                try self.ctx.waitTicket(prev_ticket);
                prev_ticket = 0;
            }
            prev_ticket = try self.encodeVisionGroupIntoAsync(
                pbuf.gpuAddr(),
                grid_h,
                grid_w,
                out_buf.gpuAddr() + g * group_out_bytes,
                b_h.gpuAddr(),
                b_norm.gpuAddr(),
                b_qkv.gpuAddr(),
                b_attn.gpuAddr(),
                b_mlp.gpuAddr(),
                b_shuf.gpuAddr(),
                b_ad1.gpuAddr(),
                b_ad2.gpuAddr(),
            );
        }
        if (prev_ticket != 0) {
            try self.ctx.waitTicket(prev_ticket);
        }

        return .{
            .gpu_buf = out_buf,
            .num_tokens = total_tokens,
            .timestamps = group_ts,
            .tokens_per_group = tokens_per_group,
            .grid_thw = .{ grid_t, grid_h, grid_w },
        };
    }

    // -------------------------------------------------------------------------
    // Audio encoding
    // -------------------------------------------------------------------------

    fn dispatchAudioLinear(
        self: *MultimodalEncoder,
        a_addr: u64,
        w_addr: u64,
        c_addr: u64,
        bias_addr: u64,
        res_addr: u64,
        M: usize,
        N: usize,
        K: usize,
        flags: u32,
    ) void {
        const pipe = self.p_aud_linear.?;
        const params = AudioLinearParams{
            .M = @intCast(M),
            .N = @intCast(N),
            .K = @intCast(K),
            .flags = flags,
        };
        const p_addr = self.ctx.pushConstants(AudioLinearParams, &params);
        self.at.setAddr(0, a_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, c_addr);
        self.at.setAddr(3, if (bias_addr != 0) bias_addr else c_addr);
        self.at.setAddr(4, if (res_addr != 0) res_addr else c_addr);
        self.at.setAddr(5, p_addr);
        self.ctx.setPipeline(pipe);
        self.ctx.setArgTable(self.at);
        self.ctx.dispatchTg(divCeil(N, 64), divCeil(M, 64), 1, pipe.simdWidth() * 4, 1, 1);
    }

    fn dispatchAudioRms(
        self: *MultimodalEncoder,
        x_addr: u64,
        w_addr: u64,
        y_addr: u64,
        L: usize,
        D: usize,
    ) void {
        const pipe = self.p_aud_rms.?;
        const params = AudioRmsParams{
            .L = @intCast(L),
            .D = @intCast(D),
            .eps = constants.AUDIO_RMS_EPS,
        };
        const p_addr = self.ctx.pushConstants(AudioRmsParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, y_addr);
        self.at.setAddr(3, p_addr);
        self.ctx.setPipeline(pipe);
        self.ctx.setArgTable(self.at);
        self.ctx.dispatchTg(@intCast(L), 1, 1, 256, 1, 1);
    }

    fn dispatchAudioDwConv(
        self: *MultimodalEncoder,
        x_addr: u64,
        w_addr: u64,
        b_addr: u64,
        y_addr: u64,
        L: usize,
        C: usize,
    ) void {
        const pipe = self.p_aud_dwconv.?;
        const params = AudioConvParams{
            .L = @intCast(L),
            .C = @intCast(C),
        };
        const p_addr = self.ctx.pushConstants(AudioConvParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, b_addr);
        self.at.setAddr(3, y_addr);
        self.at.setAddr(4, p_addr);
        self.ctx.setPipeline(pipe);
        self.ctx.setArgTable(self.at);
        self.ctx.dispatchTg(divCeil(C, 256), divCeil(L, 16), 1, 256, 1, 1);
    }

    pub fn encodeAudioPcm(
        self: *MultimodalEncoder,
        pcm_f32: []const f32,
    ) !EncodedMedia {
        const aw = self.audio_weights orelse return error.AudioWeightsNotLoaded;
        if (pcm_f32.len == 0) return error.EmptyAudioWaveform;

        const spt = constants.AUDIO_SAMPLES_PER_TOKEN; // 1920
        const num_tokens = (pcm_f32.len + spt - 1) / spt;
        const padded_len = num_tokens * spt;

        const s0_L = padded_len / constants.AUDIO_PATCH_SIZES[0];
        const max_act_elems = @max(padded_len, @max(s0_L * constants.AUDIO_HIDDEN_SIZES[0], num_tokens * constants.HIDDEN_SIZE));
        const max_mlp_elems = @max(s0_L * (constants.AUDIO_HIDDEN_SIZES[0] * 4), num_tokens * constants.HIDDEN_SIZE);

        const buf_a = try self.ctx.allocBuf(max_act_elems * 2);
        defer self.ctx.freeBuf(buf_a);
        const buf_b = try self.ctx.allocBuf(max_act_elems * 2);
        defer self.ctx.freeBuf(buf_b);
        const buf_mlp = try self.ctx.allocBuf(max_mlp_elems * 2);
        defer self.ctx.freeBuf(buf_mlp);

        const out_buf = try self.ctx.allocBuf(num_tokens * constants.HIDDEN_SIZE * 2);
        errdefer self.ctx.freeBuf(out_buf);
        try self.ctx.commitResidency();

        const dst_in = buf_a.slice(u16);
        for (pcm_f32, 0..) |sample, i| {
            dst_in[i] = f32ToBf16(sample);
        }
        @memset(dst_in[pcm_f32.len..padded_len], 0);

        try self.ctx.cmdBegin();
        try self.ctx.encBegin();

        var cur_addr = buf_a.gpuAddr();
        var tmp_addr = buf_b.gpuAddr();
        var cur_L = padded_len;
        var cur_ch: usize = 1;

        for (0..constants.AUDIO_STAGES) |s| {
            const st = aw.stages[s];
            const patch_sz = constants.AUDIO_PATCH_SIZES[s];
            const width = constants.AUDIO_HIDDEN_SIZES[s];
            const next_L = cur_L / patch_sz;
            const k_in = cur_ch * patch_sz;

            self.dispatchAudioLinear(cur_addr, st.patch_proj_w, tmp_addr, st.patch_proj_b, 0, next_L, width, k_in, LINEAR_BIAS);
            self.ctx.barrier();
            self.dispatchAudioRms(tmp_addr, st.patch_norm_w, cur_addr, next_L, width);
            self.ctx.barrier();

            const mlp_dim = width * 4;
            for (0..constants.AUDIO_DEPTHS[s]) |b_idx| {
                const blk = st.blocks[b_idx];
                self.dispatchAudioDwConv(cur_addr, blk.conv_w, blk.conv_b, buf_mlp.gpuAddr(), next_L, width);
                self.ctx.barrier();
                self.dispatchAudioRms(buf_mlp.gpuAddr(), blk.norm_w, tmp_addr, next_L, width);
                self.ctx.barrier();
                self.dispatchAudioLinear(
                    tmp_addr,
                    blk.fc1_w,
                    buf_mlp.gpuAddr(),
                    blk.fc1_b,
                    0,
                    next_L,
                    mlp_dim,
                    width,
                    LINEAR_BIAS | LINEAR_GELU,
                );
                self.ctx.barrier();
                self.dispatchAudioLinear(
                    buf_mlp.gpuAddr(),
                    blk.fc2_w,
                    tmp_addr,
                    blk.fc2_b,
                    cur_addr,
                    next_L,
                    width,
                    mlp_dim,
                    LINEAR_BIAS | LINEAR_RESIDUAL,
                );
                self.ctx.barrier();
                std.mem.swap(u64, &cur_addr, &tmp_addr);
            }
            cur_L = next_L;
            cur_ch = width;
        }

        constants.assertEq(usize, cur_L, num_tokens, "audio pyramid output length");
        constants.assertEq(usize, cur_ch, constants.AUDIO_HIDDEN_SIZES[constants.AUDIO_STAGES - 1], "audio pyramid output dim");

        self.dispatchAudioRms(cur_addr, aw.norm_w, tmp_addr, num_tokens, cur_ch);
        self.ctx.barrier();

        self.dispatchAudioLinear(
            tmp_addr,
            aw.proj_w,
            buf_mlp.gpuAddr(),
            aw.proj_b,
            0,
            num_tokens,
            constants.HIDDEN_SIZE,
            cur_ch,
            LINEAR_BIAS,
        );
        self.ctx.barrier();

        self.dispatchAudioRms(buf_mlp.gpuAddr(), aw.post_proj_norm_w, tmp_addr, num_tokens, constants.HIDDEN_SIZE);
        self.ctx.barrier();

        // Final embed_norm (WeightlessRMSNorm, eps=1e-5) matching modeling_muse_spark.py:1525
        self.dispatchWeightlessRms(tmp_addr, out_buf.gpuAddr(), num_tokens, constants.HIDDEN_SIZE, constants.RMS_NORM_EPS);

        self.ctx.encEnd();
        try self.ctx.submitAndWaitFast();

        return .{ .gpu_buf = out_buf, .num_tokens = num_tokens };
    }

    pub fn encodeAudio(
        self: *MultimodalEncoder,
        src: [:0]const u8,
    ) !EncodedMedia {
        var pcm_ptr: ?[*]f32 = null;
        var num_samples: usize = 0;
        if (media_decode_audio_24k_mono(src.ptr, &pcm_ptr, &num_samples) != 0 or pcm_ptr == null or num_samples == 0) {
            return error.AudioDecodeFailed;
        }
        defer media_free(pcm_ptr);
        return self.encodeAudioPcm(pcm_ptr.?[0..num_samples]);
    }
};

// =============================================================================
// Multimodal Prompt Builder (Media Parts + Text -> Tokens + [N_media, 8192] BF16)
// =============================================================================

pub const PreparedMediaPrompt = struct {
    prompt_tokens: []u32,
    media_embeds_bf16: []u16, // [total_media_tokens * 8192] BF16 in token appearance order
    image_tokens: usize = 0,
    video_tokens: usize = 0,
    video_frames: usize = 0,
    audio_tokens: usize = 0,
    media_encode_ms: f64 = 0.0,

    pub fn deinit(self: *PreparedMediaPrompt, allocator: Allocator) void {
        allocator.free(self.prompt_tokens);
        allocator.free(self.media_embeds_bf16);
    }
};

pub const MediaInputSpec = struct {
    image_paths: []const []const u8 = &.{},
    video_paths: []const []const u8 = &.{},
    audio_paths: []const []const u8 = &.{},
    video_fps: f64 = constants.VIDEO_TARGET_FPS,
};

pub fn prepareMediaPrompt(
    allocator: Allocator,
    encoder: *MultimodalEncoder,
    tok: *const tokenizer_mod.Tokenizer,
    prompt_text: []const u8,
    system_prompt: ?[]const u8,
    reasoning_effort: chat_template.ReasoningEffort,
    spec: MediaInputSpec,
    now_ns_fn: *const fn () u64,
) !PreparedMediaPrompt {
    const t0 = now_ns_fn();

    var parts: std.ArrayList(chat_template.ContentPart) = .empty;
    defer parts.deinit(allocator);

    var embeds: std.ArrayList(u16) = .empty;
    errdefer embeds.deinit(allocator);

    var img_toks: usize = 0;
    var vid_toks: usize = 0;
    var vid_frames: usize = 0;
    var aud_toks: usize = 0;

    const H = constants.HIDDEN_SIZE;

    for (spec.image_paths) |p| {
        const p_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{p}, 0);
        defer allocator.free(p_z);
        const enc = try encoder.encodeImage(allocator, p_z);
        defer enc.deinit(encoder.ctx);
        try parts.append(allocator, .{ .kind = .image, .token_count = enc.num_tokens });
        try embeds.appendSlice(allocator, enc.gpu_buf.slice(u16)[0 .. enc.num_tokens * H]);
        img_toks += enc.num_tokens;
    }

    for (spec.video_paths) |p| {
        const p_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{p}, 0);
        defer allocator.free(p_z);
        const enc = try encoder.encodeVideo(allocator, p_z, spec.video_fps);
        defer enc.deinit(encoder.ctx, allocator);
        for (enc.timestamps) |ts| {
            try parts.append(allocator, .{
                .kind = .video,
                .token_count = enc.tokens_per_group,
                .timestamp_sec = ts,
            });
        }
        try embeds.appendSlice(allocator, enc.gpu_buf.slice(u16)[0 .. enc.num_tokens * H]);
        vid_toks += enc.num_tokens;
        vid_frames += enc.timestamps.len * constants.VISION_TEMPORAL_PATCH;
    }

    for (spec.audio_paths) |p| {
        const p_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{p}, 0);
        defer allocator.free(p_z);
        const enc = try encoder.encodeAudio(p_z);
        defer enc.deinit(encoder.ctx);
        try parts.append(allocator, .{ .kind = .audio, .token_count = enc.num_tokens });
        try embeds.appendSlice(allocator, enc.gpu_buf.slice(u16)[0 .. enc.num_tokens * H]);
        aud_toks += enc.num_tokens;
    }

    try parts.append(allocator, .{ .kind = .text, .text = prompt_text });

    var msgs: [2]chat_template.Message = undefined;
    var nm: usize = 0;
    if (system_prompt) |sp| {
        msgs[nm] = .{ .role = .system, .content = sp };
        nm += 1;
    }
    msgs[nm] = .{ .role = .user, .parts = parts.items };
    nm += 1;

    const prompt_tokens = try chat_template.formatPromptTokens(allocator, tok, msgs[0..nm], .{
        .reasoning_effort = reasoning_effort,
        .add_generation_prompt = true,
    });
    errdefer allocator.free(prompt_tokens);

    // Verify exact 1:1 token alignment between placeholder tokens and encoded embeddings
    var seen_img: usize = 0;
    var seen_vid: usize = 0;
    var seen_aud: usize = 0;
    for (prompt_tokens) |tid| {
        if (tid == constants.IMAGE_TOKEN_ID) seen_img += 1;
        if (tid == constants.VIDEO_TOKEN_ID) seen_vid += 1;
        if (tid == constants.AUDIO_TOKEN_ID) seen_aud += 1;
    }
    constants.assertEq(usize, seen_img, img_toks, "image placeholder token alignment");
    constants.assertEq(usize, seen_vid, vid_toks, "video placeholder token alignment");
    constants.assertEq(usize, seen_aud, aud_toks, "audio placeholder token alignment");

    const media_encode_ms = @as(f64, @floatFromInt(now_ns_fn() - t0)) / 1e6;

    return .{
        .prompt_tokens = prompt_tokens,
        .media_embeds_bf16 = try embeds.toOwnedSlice(allocator),
        .image_tokens = img_toks,
        .video_tokens = vid_toks,
        .video_frames = vid_frames,
        .audio_tokens = aud_toks,
        .media_encode_ms = media_encode_ms,
    };
}

// =============================================================================
// Unit Tests (Preprocessing, Token Alignment, and Metal 4.1 Vision/Audio Math)
// =============================================================================

test "findResizeTarget smart-resize invariants across image and video resolutions" {
    // 1. face.jpeg (8640 x 5760) -> divisible by 28, <= 4096 tokens
    const face = try findResizeTarget(5760, 8640, 28, 28, 1, constants.MAX_IMAGE_TOKENS);
    try std.testing.expect(face.target_h % 28 == 0 and face.target_w % 28 == 0);
    try std.testing.expect(face.num_tokens >= 1 and face.num_tokens <= constants.MAX_IMAGE_TOKENS);
    try std.testing.expectEqual(face.token_rows * face.token_cols, face.num_tokens);

    // 2. 1366 x 768 -> 1344 x 756, 1296 tokens
    const img_t = try findResizeTarget(1366, 768, 28, 28, 1, constants.MAX_IMAGE_TOKENS);
    try std.testing.expectEqual(@as(usize, 1344), img_t.target_h);
    try std.testing.expectEqual(@as(usize, 756), img_t.target_w);
    try std.testing.expectEqual(@as(usize, 1296), img_t.num_tokens);

    // 3. 854 x 480 video frame -> 588 x 336, 252 tokens/group
    const vid_t = try findResizeTarget(854, 480, 28, 28, 1, constants.MAX_VIDEO_FRAME_TOKENS);
    try std.testing.expectEqual(@as(usize, 588), vid_t.target_h);
    try std.testing.expectEqual(@as(usize, 336), vid_t.target_w);
    try std.testing.expectEqual(@as(usize, 252), vid_t.num_tokens);

    // 4. Portrait video (1024 x 576) -> <= 256 tokens/group
    const pvid = try findResizeTarget(1024, 576, 28, 28, 1, constants.MAX_VIDEO_FRAME_TOKENS);
    try std.testing.expect(pvid.target_h % 28 == 0 and pvid.target_w % 28 == 0);
    try std.testing.expect(pvid.num_tokens <= constants.MAX_VIDEO_FRAME_TOKENS);

    // 5. Extreme aspect ratio fallback
    const wide = try findResizeTarget(10, 50000, 28, 28, 1, 256);
    try std.testing.expect(wide.num_tokens >= 1 and wide.num_tokens <= 256);
}

test "sampleVideoFrameIndices and audioTokenCount match processor_config" {
    const idx = try sampleVideoFrameIndices(std.testing.allocator, 240, 30.0, 2.0, 600);
    defer std.testing.allocator.free(idx);
    const expected = [_]usize{ 0, 15, 31, 47, 63, 79, 95, 111, 127, 143, 159, 175, 191, 207, 223, 239 };
    try std.testing.expectEqualSlices(usize, &expected, idx);

    try std.testing.expectEqual(@as(usize, 0), audioTokenCount(0));
    try std.testing.expectEqual(@as(usize, 1), audioTokenCount(1));
    try std.testing.expectEqual(@as(usize, 1), audioTokenCount(1920));
    try std.testing.expectEqual(@as(usize, 2), audioTokenCount(1921));
    try std.testing.expectEqual(@as(usize, 319), audioTokenCount(24000 * 25 + 11840));
}

test "packTemporalPatchesBf16 normalizes RGB pixels to [-1, 1] BF16" {
    // 14x14 single patch: pixel 0 -> -1.0 (0xBF80), pixel 255 -> +1.0 (0x3F80)
    var f0: [14 * 14 * 3]u8 = @splat(0);
    var f1: [14 * 14 * 3]u8 = @splat(255);
    var out: [2 * 3 * 14 * 14]u16 = @splat(0);
    packTemporalPatchesBf16(&f0, &f1, 14, 14, &out);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), bf16ToF32(out[0]), 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), bf16ToF32(out[3 * 14 * 14]), 1e-4);
}

test "multimodal prompt formatting aligns video timestamps and media placeholder tokens" {
    const alloc = std.testing.allocator;
    const parts = [_]chat_template.ContentPart{
        .{ .kind = .image, .token_count = 4 },
        .{ .kind = .video, .token_count = 3, .timestamp_sec = 0.0 },
        .{ .kind = .video, .token_count = 3, .timestamp_sec = 1.0 },
        .{ .kind = .audio, .token_count = 5 },
        .{ .kind = .text, .text = "Describe." },
    };
    const msgs = [_]chat_template.Message{
        .{ .role = .user, .parts = &parts },
    };
    const prompt = try chat_template.formatPrompt(alloc, &msgs, .{
        .reasoning_effort = .none,
        .add_generation_prompt = true,
    });
    defer alloc.free(prompt);

    try std.testing.expect(std.mem.indexOf(u8, prompt, "<|image_start|><|patch|><|patch|><|patch|><|patch|><|image_end|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, prompt, "<|vid_start|>Time: 0.00s<|video|><|video|><|video|><|vid_frame_separator|>Time: 1.00s<|video|><|video|><|video|><|vid_end|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, prompt, "<|soft_audio_start|><|audio|><|audio|><|audio|><|audio|><|audio|><|soft_audio_end|>") != null);
}

test "Metal 4.1 audio causal Conv1d, linear K=16, RMSNorm, and vision LN/RoPE/SDPA/Shuffle parity" {
    var ctx = try metal.Context.init("zig-out/bin/muse_spark_bf16.metallib");
    defer ctx.deinit();

    // Dummy non-null pointers to initialize both vision and audio pipelines
    var enc = try MultimodalEncoder.init(&ctx, VisionWeightPtrs{}, AudioWeightPtrs{});
    defer enc.deinit();

    // 1. Causal depthwise Conv1d (kernel_size=7, left_pad=6) vs exact CPU reference
    {
        const L: usize = 17;
        const C: usize = 8;
        const bx = try ctx.allocBuf(L * C * 2);
        defer ctx.freeBuf(bx);
        const bw = try ctx.allocBuf(C * 7 * 2);
        defer ctx.freeBuf(bw);
        const bb = try ctx.allocBuf(C * 2);
        defer ctx.freeBuf(bb);
        const by = try ctx.allocBuf(L * C * 2);
        defer ctx.freeBuf(by);
        try ctx.commitResidency();

        for (bx.slice(u16)[0 .. L * C], 0..) |*v, idx| {
            v.* = f32ToBf16(@sin(@as(f32, @floatFromInt(idx + 1)) * 0.17));
        }
        for (bw.slice(u16)[0 .. C * 7], 0..) |*v, idx| {
            v.* = f32ToBf16(@cos(@as(f32, @floatFromInt(idx + 1)) * 0.13) * 0.5);
        }
        for (bb.slice(u16)[0..C], 0..) |*v, idx| {
            v.* = f32ToBf16(@as(f32, @floatFromInt(idx)) * 0.05 - 0.1);
        }

        try ctx.cmdBegin();
        try ctx.encBegin();
        enc.dispatchAudioDwConv(bx.gpuAddr(), bw.gpuAddr(), bb.gpuAddr(), by.gpuAddr(), L, C);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        const x_sl = bx.slice(u16);
        const w_sl = bw.slice(u16);
        const b_sl = bb.slice(u16);
        const y_sl = by.slice(u16);

        for (0..L) |t| {
            for (0..C) |c| {
                var acc: f32 = bf16ToF32(b_sl[c]);
                for (0..7) |k| {
                    const src_t_i: isize = @as(isize, @intCast(t)) + @as(isize, @intCast(k)) - 6;
                    const xv: f32 = if (src_t_i >= 0) bf16ToF32(x_sl[@as(usize, @intCast(src_t_i)) * C + c]) else 0.0;
                    acc += xv * bf16ToF32(w_sl[c * 7 + k]);
                }
                const expected = bf16ToF32(f32ToBf16(acc));
                const got = bf16ToF32(y_sl[t * C + c]);
                try std.testing.expectApproxEqAbs(expected, got, 1e-2);
            }
        }
    }

    // 2. Audio linear Stage 0 geometry (K=16, N=256, M=120, bias) vs CPU reference
    {
        const M: usize = 120;
        const N: usize = 256;
        const K: usize = 16;
        const ba = try ctx.allocBuf(M * K * 2);
        defer ctx.freeBuf(ba);
        const bw = try ctx.allocBuf(N * K * 2);
        defer ctx.freeBuf(bw);
        const bb = try ctx.allocBuf(N * 2);
        defer ctx.freeBuf(bb);
        const bc = try ctx.allocBuf(M * N * 2);
        defer ctx.freeBuf(bc);
        try ctx.commitResidency();

        for (ba.slice(u16)[0 .. M * K], 0..) |*v, idx| v.* = f32ToBf16(@sin(@as(f32, @floatFromInt(idx % 31)) * 0.1));
        for (bw.slice(u16)[0 .. N * K], 0..) |*v, idx| v.* = f32ToBf16(@cos(@as(f32, @floatFromInt(idx % 29)) * 0.1));
        for (bb.slice(u16)[0..N], 0..) |*v, idx| v.* = f32ToBf16(@as(f32, @floatFromInt(idx % 7)) * 0.05);

        try ctx.cmdBegin();
        try ctx.encBegin();
        enc.dispatchAudioLinear(ba.gpuAddr(), bw.gpuAddr(), bc.gpuAddr(), bb.gpuAddr(), 0, M, N, K, LINEAR_BIAS);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        const a_sl = ba.slice(u16);
        const w_sl = bw.slice(u16);
        const b_sl = bb.slice(u16);
        const c_sl = bc.slice(u16);
        for (0..M) |r| {
            for (0..N) |col| {
                var acc: f32 = bf16ToF32(b_sl[col]);
                for (0..K) |k| {
                    acc += bf16ToF32(a_sl[r * K + k]) * bf16ToF32(w_sl[col * K + k]);
                }
                try std.testing.expectApproxEqAbs(acc, bf16ToF32(c_sl[r * N + col]), 0.05);
            }
        }
    }

    // 3. Vision LayerNorm (D=1536) + WeightlessRMSNorm (D=256) + PixelShuffle 2x2
    {
        const N_ln: usize = 4;
        const D_ln: usize = 1536;
        const bx = try ctx.allocBuf(N_ln * D_ln * 2);
        defer ctx.freeBuf(bx);
        const bw = try ctx.allocBuf(D_ln * 2);
        defer ctx.freeBuf(bw);
        const bb = try ctx.allocBuf(D_ln * 2);
        defer ctx.freeBuf(bb);
        const by = try ctx.allocBuf(N_ln * D_ln * 2);
        defer ctx.freeBuf(by);
        try ctx.commitResidency();

        for (bx.slice(u16)[0 .. N_ln * D_ln], 0..) |*v, idx| v.* = f32ToBf16(@sin(@as(f32, @floatFromInt(idx % 59)) * 0.2) + 0.5);
        for (bw.slice(u16)[0..D_ln], 0..) |*v, idx| v.* = f32ToBf16(1.0 + @as(f32, @floatFromInt(idx % 5)) * 0.05);
        for (bb.slice(u16)[0..D_ln], 0..) |*v, idx| v.* = f32ToBf16(@as(f32, @floatFromInt(idx % 3)) * 0.02);

        try ctx.cmdBegin();
        try ctx.encBegin();
        enc.dispatchVisionLN(bx.gpuAddr(), bw.gpuAddr(), bb.gpuAddr(), by.gpuAddr(), N_ln, D_ln);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        const x_sl = bx.slice(u16);
        const w_sl = bw.slice(u16);
        const b_sl = bb.slice(u16);
        const y_sl = by.slice(u16);
        for (0..N_ln) |r| {
            var sum: f32 = 0.0;
            for (0..D_ln) |d| sum += bf16ToF32(x_sl[r * D_ln + d]);
            const mean = sum / @as(f32, @floatFromInt(D_ln));
            var vsum: f32 = 0.0;
            for (0..D_ln) |d| {
                const diff = bf16ToF32(x_sl[r * D_ln + d]) - mean;
                vsum += diff * diff;
            }
            const inv_std = 1.0 / @sqrt(vsum / @as(f32, @floatFromInt(D_ln)) + constants.VISION_LN_EPS);
            for (0..D_ln) |d| {
                const ref = (bf16ToF32(x_sl[r * D_ln + d]) - mean) * inv_std * bf16ToF32(w_sl[d]) + bf16ToF32(b_sl[d]);
                try std.testing.expectApproxEqAbs(ref, bf16ToF32(y_sl[r * D_ln + d]), 2e-2);
            }
        }
    }

    // 4. Vision 2x2 Pixel Shuffle
    {
        const gh: usize = 2;
        const gw: usize = 4;
        const D: usize = 4;
        const bsrc = try ctx.allocBuf(gh * gw * D * 2);
        defer ctx.freeBuf(bsrc);
        const bdst = try ctx.allocBuf((gh / 2) * (gw / 2) * (D * 4) * 2);
        defer ctx.freeBuf(bdst);
        try ctx.commitResidency();

        const src_sl = bsrc.slice(u16);
        for (0..gh * gw * D) |idx| src_sl[idx] = f32ToBf16(@floatFromInt(idx));

        try ctx.cmdBegin();
        try ctx.encBegin();
        const shp = VisionShuffleParams{ .grid_h = gh, .grid_w = gw, .D = D };
        const shp_addr = ctx.pushConstants(VisionShuffleParams, &shp);
        enc.at.setAddr(0, bsrc.gpuAddr());
        enc.at.setAddr(1, bdst.gpuAddr());
        enc.at.setAddr(2, shp_addr);
        ctx.setPipeline(enc.p_vis_shuffle.?);
        ctx.setArgTable(enc.at);
        ctx.dispatchThreads(D * 4, (gh / 2) * (gw / 2), 1, 32, 8, 1);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        const dst_sl = bdst.slice(u16);
        // Token 0 = block (0,0) -> patches (0,0)=0, (0,1)=1, (1,0)=4, (1,1)=5; ch 0 -> values [0, 4, 16, 20]
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), bf16ToF32(dst_sl[0]), 1e-3);
        try std.testing.expectApproxEqAbs(@as(f32, 4.0), bf16ToF32(dst_sl[1]), 1e-3);
        try std.testing.expectApproxEqAbs(@as(f32, 16.0), bf16ToF32(dst_sl[2]), 1e-3);
        try std.testing.expectApproxEqAbs(@as(f32, 20.0), bf16ToF32(dst_sl[3]), 1e-3);
        // Token 1 = block (0,1) -> patches (0,2)=2, (0,3)=3, (1,2)=6, (1,3)=7; ch 0 -> [8, 12, 24, 28]
        try std.testing.expectApproxEqAbs(@as(f32, 8.0), bf16ToF32(dst_sl[16]), 1e-3);
        try std.testing.expectApproxEqAbs(@as(f32, 12.0), bf16ToF32(dst_sl[17]), 1e-3);
        try std.testing.expectApproxEqAbs(@as(f32, 24.0), bf16ToF32(dst_sl[18]), 1e-3);
        try std.testing.expectApproxEqAbs(@as(f32, 28.0), bf16ToF32(dst_sl[19]), 1e-3);
    }
}
