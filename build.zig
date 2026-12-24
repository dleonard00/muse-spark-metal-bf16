const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});

    const optimize: std.builtin.OptimizeMode = b.option(
        std.builtin.OptimizeMode,
        "optimize",
        "Optimization mode: ReleaseFast (default), ReleaseSafe, ReleaseSmall, Debug",
    ) orelse switch (b.graph.release_mode) {
        .off, .any, .fast => .ReleaseFast,
        .safe => .ReleaseSafe,
        .small => .ReleaseSmall,
    };

    const sdk_path = b.option(
        []const u8,
        "sdk-path",
        "macOS SDK path",
    ) orelse "/Applications/Xcode-27.2.0.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX27.2.sdk";

    // 1. Compile Metal 4.1 shaders -> muse_spark_bf16.metallib
    // If M2+ metal/ sources exist on disk, compile them; otherwise compile an M1
    // foundation kernel set (GPU-striped first-touch + bandwidth + NAX BF16 bench)
    // generated inside Zig's build cache so M1 compiles cleanly without creating
    // unowned files in metal/.
    const has_real_metal = blk: {
        std.Io.Dir.cwd().access(b.graph.io, b.pathResolve(&.{"metal/common.metal"}), .{}) catch break :blk false;
        break :blk true;
    };

    const metallib_file = blk: {
        if (has_real_metal) {
            const candidate_sources = [_]struct {
                src: []const u8,
                air: []const u8,
                fast_math: bool = true,
                define: ?[]const u8 = null,
            }{
                .{ .src = "metal/kernels_bf16.metal", .air = "kernels_bf16.air" },
                .{ .src = "metal/kernels_attention.metal", .air = "kernels_attention.air" },
                .{ .src = "metal/kernels_moe.metal", .air = "kernels_moe.air" },
                .{ .src = "metal/kernels_vision.metal", .air = "kernels_vision.air" },
                .{ .src = "metal/kernels_audio.metal", .air = "kernels_audio.air" },
                .{ .src = "metal/kernels_kimi.metal", .air = "kernels_kimi.air" },
                .{ .src = "metal/kernels_draft.metal", .air = "kernels_draft.air" },
            };

            var airs: std.ArrayList(std.Build.LazyPath) = .empty;
            for (candidate_sources) |cs| {
                std.Io.Dir.cwd().access(b.graph.io, b.pathResolve(&.{cs.src}), .{}) catch continue;
                const mc = b.addSystemCommand(&.{
                    "xcrun",
                    "-sdk",
                    "macosx",
                    "metal",
                    "-std=metal4.1",
                    "-O3",
                    if (cs.fast_math) "-ffast-math" else "-fno-fast-math",
                });
                if (cs.define) |def| mc.addArg(def);
                mc.addArg("-I");
                mc.addDirectoryArg(b.path("metal"));
                mc.addArg("-c");
                mc.addFileArg(b.path(cs.src));
                mc.addFileInput(b.path("metal/common.metal"));
                mc.addArg("-o");
                airs.append(b.allocator, mc.addOutputFileArg(cs.air)) catch @panic("OOM");
            }
            if (airs.items.len > 0) {
                const mlib_cmd = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metallib" });
                for (airs.items) |air| mlib_cmd.addFileArg(air);
                mlib_cmd.addArg("-o");
                break :blk mlib_cmd.addOutputFileArg("muse_spark_bf16.metallib");
            }
        }

        const wf = b.addWriteFiles();
        const m1_metal = wf.add("m1_foundation.metal",
            \\#include <metal_stdlib>
            \\#include <metal_tensor>
            \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
            \\using namespace metal;
            \\using namespace mpp::tensor_ops;
            \\
            \\struct TouchParams {
            \\    uint64_t num_vec;
            \\    uint64_t seed;
            \\};
            \\
            \\// Striped first-touch across M5 Ultra memory channels so pages distribute
            \\// across both dies before CPU F_NOCACHE pread fills Tier-1 expert slabs.
            \\kernel void mm_first_touch_striped(
            \\    device ulong2* dst       [[buffer(0)]],
            \\    constant TouchParams& p  [[buffer(1)]],
            \\    uint tid                 [[thread_position_in_grid]],
            \\    uint grid_size           [[threads_per_grid]]
            \\) {
            \\    uint64_t n = p.num_vec;
            \\    ulong2 val = ulong2(p.seed, p.seed ^ 0xA5A55A5A3C3CC3C3ull);
            \\    for (uint64_t i = (uint64_t)tid; i < n; i += (uint64_t)grid_size) {
            \\        dst[i] = val;
            \\    }
            \\}
            \\
            \\kernel void mm_bench_copy_bw(
            \\    device const ulong2* src [[buffer(0)]],
            \\    device ulong2* dst       [[buffer(1)]],
            \\    constant TouchParams& p  [[buffer(2)]],
            \\    uint tid                 [[thread_position_in_grid]],
            \\    uint grid_size           [[threads_per_grid]]
            \\) {
            \\    uint64_t n = p.num_vec;
            \\    for (uint64_t i = (uint64_t)tid; i < n; i += (uint64_t)grid_size) {
            \\        dst[i] = src[i];
            \\    }
            \\}
            \\
            \\struct MatMulParams {
            \\    int32_t M;
            \\    int32_t N;
            \\    int32_t K;
            \\};
            \\
            \\kernel void mm_bench_nax_bf16(
            \\    device bfloat* A         [[buffer(0)]],
            \\    device bfloat* B         [[buffer(1)]],
            \\    device float* C          [[buffer(2)]],
            \\    constant MatMulParams& p [[buffer(3)]],
            \\    uint2 tgid               [[threadgroup_position_in_grid]]
            \\) {
            \\    constexpr auto desc = matmul2d_descriptor(
            \\        64, 64, static_cast<int>(dynamic_extent),
            \\        false, true, false
            \\    );
            \\    matmul2d<desc, execution_simdgroups<4>> op;
            \\    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
            \\    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
            \\    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(p.N, p.M));
            \\    auto mA = tA.slice(0, (int32_t)(tgid.y * 64));
            \\    auto mB = tB.slice(0, (int32_t)(tgid.x * 64));
            \\    auto mC = tC.slice((int32_t)(tgid.x * 64), (int32_t)(tgid.y * 64));
            \\    op.run(mA, mB, mC);
            \\}
            \\
        );

        const mc = b.addSystemCommand(&.{
            "xcrun",
            "-sdk",
            "macosx",
            "metal",
            "-std=metal4.1",
            "-O3",
            "-ffast-math",
            "-c",
        });
        mc.addFileArg(m1_metal);
        mc.addArg("-o");
        const air = mc.addOutputFileArg("m1_foundation.air");

        const mlib_cmd = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metallib" });
        mlib_cmd.addFileArg(air);
        mlib_cmd.addArg("-o");
        break :blk mlib_cmd.addOutputFileArg("muse_spark_bf16.metallib");
    };

    const install_mlib = b.addInstallBinFile(metallib_file, "muse_spark_bf16.metallib");
    b.getInstallStep().dependOn(&install_mlib.step);

    // 2. Compile Objective-C++ Metal 4.1 bridge, C11 RDMA transport, and Obj-C macOS media bridge
    const metal_bridge_cmd = b.addSystemCommand(&.{
        "xcrun",
        "-sdk",
        "macosx",
        "clang++",
        "-O3",
        "-std=c++20",
        "-fobjc-arc",
        "-arch",
        "arm64",
        "-mmacosx-version-min=26.2",
        "-I",
    });
    metal_bridge_cmd.addDirectoryArg(b.path("native"));
    metal_bridge_cmd.addArg("-c");
    metal_bridge_cmd.addFileArg(b.path("native/metal_bridge.mm"));
    metal_bridge_cmd.addFileInput(b.path("native/metal_bridge.h"));
    metal_bridge_cmd.addArg("-o");
    const metal_bridge_obj = metal_bridge_cmd.addOutputFileArg("metal_bridge.o");

    const rdma_cmd = b.addSystemCommand(&.{
        "xcrun",
        "-sdk",
        "macosx",
        "clang",
        "-O3",
        "-std=c11",
        "-arch",
        "arm64",
        "-mmacosx-version-min=26.2",
        "-I",
    });
    rdma_cmd.addDirectoryArg(b.path("native"));
    rdma_cmd.addArg("-c");
    rdma_cmd.addFileArg(b.path("native/rdma_transport.c"));
    rdma_cmd.addFileInput(b.path("native/rdma_transport.h"));
    rdma_cmd.addArg("-o");
    const rdma_obj = rdma_cmd.addOutputFileArg("rdma_transport.o");

    const media_cmd = b.addSystemCommand(&.{
        "xcrun",
        "-sdk",
        "macosx",
        "clang",
        "-O3",
        "-fobjc-arc",
        "-arch",
        "arm64",
        "-mmacosx-version-min=26.2",
        "-I",
    });
    media_cmd.addDirectoryArg(b.path("native"));
    media_cmd.addArg("-c");
    media_cmd.addFileArg(b.path("native/media_macos.m"));
    media_cmd.addFileInput(b.path("native/media_macos.h"));
    media_cmd.addArg("-o");
    const media_obj = media_cmd.addOutputFileArg("media_macos.o");

    const linkNative = struct {
        fn apply(
            b_ref: *std.Build,
            mod: *std.Build.Module,
            sdk: []const u8,
            mb_obj: std.Build.LazyPath,
            r_obj: std.Build.LazyPath,
            m_obj: std.Build.LazyPath,
        ) void {
            mod.addIncludePath(b_ref.path("native"));
            mod.addSystemIncludePath(.{ .cwd_relative = b_ref.fmt("{s}/usr/include", .{sdk}) });
            mod.addSystemFrameworkPath(.{ .cwd_relative = b_ref.fmt("{s}/System/Library/Frameworks", .{sdk}) });
            mod.addLibraryPath(.{ .cwd_relative = b_ref.fmt("{s}/usr/lib", .{sdk}) });

            mod.addObjectFile(mb_obj);
            mod.addObjectFile(r_obj);
            mod.addObjectFile(m_obj);

            mod.linkFramework("Metal", .{});
            mod.linkFramework("Foundation", .{});
            mod.linkFramework("IOKit", .{});
            mod.linkFramework("CoreGraphics", .{});
            mod.linkFramework("ImageIO", .{});
            mod.linkFramework("Accelerate", .{});
            mod.linkFramework("CoreMedia", .{});
            mod.linkFramework("AVFoundation", .{});
            mod.linkFramework("AudioToolbox", .{});
            mod.linkFramework("CoreVideo", .{});
            mod.linkSystemLibrary("c++", .{});
            mod.linkSystemLibrary("objc", .{});
        }
    }.apply;

    // 3. Executable: muse-spark-bf16
    const root_module = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    linkNative(b, root_module, sdk_path, metal_bridge_obj, rdma_obj, media_obj);

    const exe = b.addExecutable(.{
        .name = "muse-spark-bf16",
        .root_module = root_module,
    });
    b.installArtifact(exe);

    // 4. Unit tests (`zig build test`)
    const test_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    linkNative(b, test_mod, sdk_path, metal_bridge_obj, rdma_obj, media_obj);

    const unit_tests = b.addTest(.{ .root_module = test_mod });
    const run_tests = b.addRunArtifact(unit_tests);
    run_tests.step.dependOn(&install_mlib.step);
    run_tests.has_side_effects = true;
    const test_step = b.step("test", "Run Zig unit tests");
    test_step.dependOn(&run_tests.step);
}
