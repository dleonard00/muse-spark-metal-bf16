const std = @import("std");
const constants = @import("constants.zig");
const rdma = @import("rdma.zig");
const metal = @import("metal.zig");
const arena = @import("arena.zig");
const safetensors = @import("safetensors.zig");
const cluster = @import("cluster.zig");
const shard_locator = @import("shard_locator.zig");
const tier_bank = @import("tier_bank.zig");
const kernels = @import("kernels.zig");
const kv_cache = @import("kv_cache.zig");
const speculative = @import("speculative.zig");
const bf16_zip12 = @import("bf16_zip12.zig");
const bf16_zip11 = @import("bf16_zip11.zig");
const bf16_zip10 = @import("bf16_zip10.zig");
const engine_mod = @import("engine.zig");
const tokenizer_mod = @import("tokenizer.zig");
const chat_template = @import("chat_template.zig");
const model_registry = @import("model_registry.zig");
const chat_xtml = @import("models/kimi_k3/chat_xtml.zig");
const kimi_vision = @import("models/kimi_k3/vision.zig");
const engine_kimi = @import("models/kimi_k3/engine_kimi.zig");
const mm_mod = @import("multimodal.zig");
const server = @import("server.zig");

const CFile = opaque {};
extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*CFile;
extern "c" fn fread(ptr: [*]u8, size: usize, nmemb: usize, stream: *CFile) usize;
extern "c" fn fwrite(ptr: [*]const u8, size: usize, nmemb: usize, stream: *CFile) usize;
extern "c" fn fseek(stream: *CFile, offset: c_long, whence: c_int) c_int;
extern "c" fn ftell(stream: *CFile) c_long;
extern "c" fn fclose(stream: *CFile) c_int;
const SEEK_SET: c_int = 0;
const SEEK_END: c_int = 2;

const Allocator = std.mem.Allocator;

const Timespec = extern struct {
    tv_sec: i64,
    tv_nsec: i64,
};
extern "c" fn clock_gettime(clk_id: i32, tp: *Timespec) i32;
extern "c" fn _NSGetExecutablePath(buf: [*]u8, bufsize: *u32) i32;
extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;
extern "c" fn signal(sig: c_int, handler: *const fn (c_int) callconv(.c) void) usize;
const CLOCK_MONOTONIC: i32 = 6;
const SIGINT: c_int = 2;
const SIGTERM: c_int = 15;

var g_active_server: ?*server.Server = null;
fn handleServeSignal(_: c_int) callconv(.c) void {
    if (g_active_server) |srv| srv.stop();
}

fn nowNs() u64 {
    var ts: Timespec = undefined;
    _ = clock_gettime(CLOCK_MONOTONIC, &ts);
    return @as(u64, @intCast(ts.tv_sec)) * 1_000_000_000 + @as(u64, @intCast(ts.tv_nsec));
}

fn defaultMetallibPath(allocator: Allocator) ![:0]u8 {
    var path_buf: [1024]u8 = undefined;
    var sz: u32 = path_buf.len;
    if (_NSGetExecutablePath(&path_buf, &sz) == 0) {
        const exe = std.mem.sliceTo(&path_buf, 0);
        if (std.mem.lastIndexOfScalar(u8, exe, '/')) |slash| {
            return std.fmt.allocPrintSentinel(allocator, "{s}/muse_spark_bf16.metallib", .{exe[0..slash]}, 0);
        }
    }
    return std.fmt.allocPrintSentinel(allocator, "zig-out/bin/muse_spark_bf16.metallib", .{}, 0);
}

fn printOut(comptime fmt: []const u8, args: anytype) void {
    var buf: [4096]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, fmt, args) catch {
        std.debug.print(fmt, args);
        return;
    };
    _ = std.c.write(1, s.ptr, s.len);
}

// ============================================================================
// M1 Subcommand: `cluster [--json] [--no-peer]`
// ============================================================================

fn runCluster(allocator: Allocator, argv: []const [*:0]const u8) !void {
    var as_json = false;
    var probe_peer = true;
    for (argv) |arg_z| {
        const a = std.mem.span(arg_z);
        if (std.mem.eql(u8, a, "--json")) as_json = true;
        if (std.mem.eql(u8, a, "--no-peer")) probe_peer = false;
    }

    var rep = try cluster.discover(allocator, probe_peer);
    defer rep.deinit(allocator);

    const gib: f64 = 1024.0 * 1024.0 * 1024.0;
    if (as_json) {
        printOut(
            \\{{
            \\  "local_hostname": "{s}",
            \\  "local_rank": {d},
            \\  "phys_ram_bytes": {d},
            \\  "node_budget_bytes": {d},
            \\  "cpu_cores": {d},
            \\  "disk_free_bytes": {d},
            \\  "lan_ip": "{s}",
            \\  "peer_host": "{s}",
            \\  "peer_ssh_reachable": {},
            \\  "peer_hostname": "{s}",
            \\  "peer_ram_bytes": {d},
            \\  "peer_disk_free_bytes": {d},
            \\  "gateway_bottom_gb": {d:.1},
            \\  "gateway_tops_gb": {d:.1},
            \\  "rdma_devices": [
        ,
            .{
                rep.local_hostname,
                rep.local_rank,
                rep.phys_ram_bytes,
                rep.node_budget_bytes,
                rep.cpu_cores,
                rep.disk_free_bytes,
                rep.lan_ip,
                rep.peer_host,
                rep.peer_ssh_reachable,
                rep.peer_hostname,
                rep.peer_ram_bytes,
                rep.peer_disk_free_bytes,
                rep.gateway_bottom_gb,
                rep.gateway_tops_gb,
            },
        );
        for (rep.rdma_devices.items, 0..) |d, idx| {
            if (idx > 0) printOut(",", .{});
            printOut(
                "{{\"name\":\"{s}\",\"active\":{},\"ipv4\":\"{s}\",\"sgid_index\":{d}}}",
                .{ d.nameSlice(), d.is_active != 0, d.ipv4Slice(), d.sgid_index },
            );
        }
        printOut("],\n  \"tb5_interfaces\": [", .{});
        for (rep.tb5_interfaces.items, 0..) |ni, idx| {
            if (idx > 0) printOut(",", .{});
            printOut("{{\"name\":\"{s}\",\"ipv4\":\"{s}\"}}", .{ ni.nameSlice(), ni.ipv4Slice() });
        }
        printOut("],\n  \"peer_rdma_active\": [", .{});
        for (rep.peer_rdma_active.items, 0..) |p, idx| {
            if (idx > 0) printOut(",", .{});
            printOut("\"{s}\"", .{p});
        }
        printOut("],\n  \"conflicts\": [", .{});
        for (rep.conflicts.items, 0..) |c, idx| {
            if (idx > 0) printOut(",", .{});
            printOut("{{\"host\":\"{s}\",\"process\":\"{s}\"}}", .{ c.host, c.process });
        }
        printOut("]\n}}\n", .{});
    } else {
        printOut("=== muse-spark-bf16 cluster ===\n", .{});
        printOut("Local: {s} (rank={d}, cores={d}, RAM={d:.1} GiB, budget<={d:.1} GiB, disk_free={d:.1} GiB, LAN={s})\n", .{
            rep.local_hostname,
            rep.local_rank,
            rep.cpu_cores,
            @as(f64, @floatFromInt(rep.phys_ram_bytes)) / gib,
            @as(f64, @floatFromInt(rep.node_budget_bytes)) / gib,
            @as(f64, @floatFromInt(rep.disk_free_bytes)) / gib,
            rep.lan_ip,
        });
        printOut("Local active RDMA rails ({d}):\n", .{rep.activeLocalRailsCount()});
        for (rep.rdma_devices.items) |d| {
            if (d.is_active != 0) {
                printOut("  - {s}: ipv4={s} sgid_index={d} mtu_code={d}\n", .{ d.nameSlice(), d.ipv4Slice(), d.sgid_index, d.active_mtu });
            }
        }
        printOut("Peer ({s}): reachable={} hostname={s} RAM={d:.1} GiB disk_free={d:.1} GiB\n", .{
            rep.peer_host,
            rep.peer_ssh_reachable,
            rep.peer_hostname,
            @as(f64, @floatFromInt(rep.peer_ram_bytes)) / gib,
            @as(f64, @floatFromInt(rep.peer_disk_free_bytes)) / gib,
        });
        if (rep.conflicts.items.len > 0) {
            printOut("Active GPU service conflicts detected (stop conflicting GPU services before `serve`):\n", .{});
            for (rep.conflicts.items) |c| {
                printOut("  - {s}: {s}\n", .{ c.host, c.process });
            }
        } else {
            printOut("Conflicts: none\n", .{});
        }
    }
}

// ============================================================================
// M1 Subcommand: `inspect-model [--model <dir>] [--json]`
// ============================================================================

fn runInspectModel(allocator: Allocator, argv: []const [*:0]const u8) !void {
    var model_arg: ?[]const u8 = null;
    var as_json = false;
    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const a = std.mem.span(argv[i]);
        if (std.mem.eql(u8, a, "--model") and i + 1 < argv.len) {
            i += 1;
            model_arg = std.mem.span(argv[i]);
        } else if (std.mem.eql(u8, a, "--json")) {
            as_json = true;
        }
    }

    const dir = try shard_locator.resolveModelDir(allocator, model_arg);
    defer allocator.free(dir);

    var insp = try shard_locator.inspectModelDir(allocator, dir);
    defer insp.deinit(allocator);

    if (as_json) {
        printOut(
            \\{{
            \\  "model_dir": "{s}",
            \\  "model_family": "{s}",
            \\  "precision": "{s}",
            \\  "index_found": {},
            \\  "complete": {},
            \\  "expected_shards": {d},
            \\  "valid_shards": {d},
            \\  "missing_shards": {d},
            \\  "incomplete_shards": {d},
            \\  "ignored_temp_files": {d},
            \\  "total_tensors": {d},
            \\  "model_tensor_bytes": {d},
            \\  "model_disk_bytes": {d},
            \\  "bf16_tensor_bytes": {d},
            \\  "f32_tensor_bytes": {d},
            \\  "u8_tensor_bytes": {d},
            \\  "non_expert_tensor_bytes": {d},
            \\  "rank0_expert_bytes": {d},
            \\  "rank1_expert_bytes": {d},
            \\  "matches_muse_spark_816b_bf16": {},
            \\  "matches_kimi_k31_pro": {}
            \\}}
            \\
        ,
            .{
                insp.model_dir,
                insp.family.idString(),
                insp.family.precisionString(),
                insp.index_found,
                insp.isComplete(),
                insp.expected_shards,
                insp.valid_shards,
                insp.missing_shards,
                insp.incomplete_shards,
                insp.ignored_temp_files,
                insp.total_tensors,
                insp.model_tensor_bytes,
                insp.model_disk_bytes,
                insp.bf16_tensor_bytes,
                insp.f32_tensor_bytes,
                insp.u8_tensor_bytes,
                insp.non_expert_tensor_bytes,
                insp.rank0_expert_bytes,
                insp.rank1_expert_bytes,
                insp.matches_muse_spark_816b_bf16,
                insp.matches_kimi_k31_pro,
            },
        );
    } else {
        const tib: f64 = 1024.0 * 1024.0 * 1024.0 * 1024.0;
        printOut("=== muse-spark-bf16 inspect-model ===\n", .{});
        printOut("Directory: {s} (family={s}, precision={s})\n", .{
            insp.model_dir,
            insp.family.idString(),
            insp.family.precisionString(),
        });
        printOut("Shards: {d}/{d} valid (missing={d}, incomplete={d}, ignored_temp={d})\n", .{
            insp.valid_shards,
            insp.expected_shards,
            insp.missing_shards,
            insp.incomplete_shards,
            insp.ignored_temp_files,
        });
        printOut("Tensors: {d} | model_tensor_bytes={d} ({d:.3} TiB) | disk_bytes={d}\n", .{
            insp.total_tensors,
            insp.model_tensor_bytes,
            @as(f64, @floatFromInt(insp.model_tensor_bytes)) / tib,
            insp.model_disk_bytes,
        });
        printOut("Partition: non_expert={d} | rank0_experts={d} | rank1_experts={d}\n", .{
            insp.non_expert_tensor_bytes,
            insp.rank0_expert_bytes,
            insp.rank1_expert_bytes,
        });
        printOut("Muse-Spark-Open-816B-A42B BF16 contract match: {}\n", .{insp.matches_muse_spark_816b_bf16});
        printOut("Kimi-K3.1-Pro MXFP4+BF16 contract match: {}\n", .{insp.matches_kimi_k31_pro});
    }

    if (!insp.index_found or !insp.isComplete()) {
        return error.IncompleteModelShards;
    }
}

// ============================================================================
// M1 Subcommand: `verify-rdma --rank <0|1> [--bytes <N>] [--iters <N>]`
// ============================================================================

fn runVerifyRdma(allocator: Allocator, argv: []const [*:0]const u8) !void {
    var rank: i32 = -1;
    var peer_ip: [:0]const u8 = "192.168.0.1";
    var port: u16 = constants.DEFAULT_RDMA_PORT;
    var dev0: ?[:0]const u8 = "auto";
    var dev1: ?[:0]const u8 = "auto";
    var nbytes: usize = 1048576; // 1 MiB default (lightweight for M1)
    var iters: usize = 8;

    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const a = std.mem.span(argv[i]);
        if (std.mem.eql(u8, a, "--rank") and i + 1 < argv.len) {
            i += 1;
            rank = try std.fmt.parseInt(i32, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--peer") and i + 1 < argv.len) {
            i += 1;
            peer_ip = std.mem.span(argv[i]);
        } else if (std.mem.eql(u8, a, "--port") and i + 1 < argv.len) {
            i += 1;
            port = try std.fmt.parseInt(u16, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--dev0") and i + 1 < argv.len) {
            i += 1;
            dev0 = std.mem.span(argv[i]);
        } else if (std.mem.eql(u8, a, "--dev1") and i + 1 < argv.len) {
            i += 1;
            const v = std.mem.span(argv[i]);
            dev1 = if (v.len == 0 or std.mem.eql(u8, v, "none")) null else v;
        } else if (std.mem.eql(u8, a, "--rails") and i + 1 < argv.len) {
            i += 1;
            dev0 = std.mem.span(argv[i]);
            dev1 = "auto";
        } else if (std.mem.eql(u8, a, "--bytes") and i + 1 < argv.len) {
            i += 1;
            nbytes = try std.fmt.parseInt(usize, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--iters") and i + 1 < argv.len) {
            i += 1;
            iters = try std.fmt.parseInt(usize, std.mem.span(argv[i]), 10);
        }
    }

    if (rank != 0 and rank != 1) {
        std.debug.print("[verify-rdma] Please pass --rank 0 or --rank 1\n", .{});
        return error.InvalidRank;
    }

    var r = try rdma.Rdma.init(rank, 2, peer_ip, port, dev0, dev1);
    defer r.deinit();

    const num_rails = r.numRails();
    const count_bf16 = @max(@as(usize, 1), nbytes / 2);
    const in_buf = try allocator.alloc(u16, count_bf16);
    defer allocator.free(in_buf);
    const out_buf = try allocator.alloc(u16, count_bf16);
    defer allocator.free(out_buf);

    // 1. Small (< 32 KiB) round-robin rail check across all active rails (8 KiB each)
    const small_cnt: usize = @min(count_bf16, 4096);
    @memset(in_buf[0..small_cnt], if (rank == 0) @as(u16, 0x3F80) else @as(u16, 0x4000)); // 1.0 + 2.0 = 3.0 (0x4040)
    const n_small_probes: usize = @intCast(@max(2, num_rails));
    for (0..n_small_probes) |_| {
        try r.allReduceSumBf16(in_buf.ptr, out_buf.ptr, small_cnt);
        constants.assertAlways(out_buf[0] == 0x4040 and out_buf[small_cnt - 1] == 0x4040, "small BF16 AllReduce checksum");
    }

    // 2. Full requested size (>= 32 KiB multi-rail striped) check
    @memset(in_buf, if (rank == 0) @as(u16, 0x3F80) else @as(u16, 0x4000));
    try r.allReduceSumBf16(in_buf.ptr, out_buf.ptr, count_bf16);
    constants.assertAlways(out_buf[0] == 0x4040 and out_buf[count_bf16 / 2] == 0x4040 and out_buf[count_bf16 - 1] == 0x4040, "BF16 AllReduce checksum");

    try r.barrier();
    const t0 = nowNs();
    for (0..iters) |_| {
        try r.allReduceSumBf16(in_buf.ptr, out_buf.ptr, count_bf16);
    }
    const elapsed_ns = nowNs() - t0;
    const avg_us = @as(f64, @floatFromInt(elapsed_ns)) / @as(f64, @floatFromInt(@max(@as(usize, 1), iters))) / 1000.0;
    const st = r.getStats();

    if (rank == 0) {
        const nr: usize = @intCast(@max(1, @min(num_rails, @as(i32, rdma.MAX_RAILS))));
        printOut("{{\n  \"status\": \"ok\",\n  \"world_size\": 2,\n  \"rank\": 0,\n  \"num_rails\": {d},\n  \"rdma_rails\": [", .{num_rails});
        for (0..nr) |ri| {
            if (ri > 0) printOut(", ", .{});
            printOut("\"{s}\"", .{r.railName(@intCast(ri))});
        }
        printOut("],\n  \"bytes\": {d},\n  \"iters\": {d},\n  \"avg_us\": {d:.2},\n  \"per_rail_bytes_sent\": [", .{ count_bf16 * 2, iters, avg_us });
        for (0..nr) |ri| {
            if (ri > 0) printOut(", ", .{});
            printOut("{d}", .{st.per_rail_bytes_sent[ri]});
        }
        printOut("],\n  \"per_rail_bytes_recv\": [", .{});
        for (0..nr) |ri| {
            if (ri > 0) printOut(", ", .{});
            printOut("{d}", .{st.per_rail_bytes_recv[ri]});
        }
        printOut(
            "],\n  \"rdma_allreduce_ops\": {d},\n  \"rdma_allreduce_ms_total\": {d:.3},\n  \"peer_alive\": {}\n}}\n",
            .{ st.rdma_allreduce_ops, st.allreduceMsTotal(), r.isPeerAlive() },
        );
    }
}

// ============================================================================
// M1 Subcommand: `hw-bench [--solo] [--bytes <N>]`
// ============================================================================

const TouchParams = extern struct { num_vec: u64, seed: u64 };
const MatMulParams = extern struct { M: i32, N: i32, K: i32 };

fn runHwBench(allocator: Allocator, argv: []const [*:0]const u8) !void {
    var copy_bytes: usize = 256 * 1024 * 1024; // safe 256 MiB default while other services run
    var mlib_override: ?[:0]const u8 = null;

    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const a = std.mem.span(argv[i]);
        if (std.mem.eql(u8, a, "--bytes") and i + 1 < argv.len) {
            i += 1;
            copy_bytes = try std.fmt.parseInt(usize, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--metallib") and i + 1 < argv.len) {
            i += 1;
            mlib_override = std.mem.span(argv[i]);
        }
    }

    const mlib = if (mlib_override) |p| try std.fmt.allocPrintSentinel(allocator, "{s}", .{p}, 0) else try defaultMetallibPath(allocator);
    defer allocator.free(mlib);

    metal.setQosInteractive();
    var ctx = try metal.Context.init(mlib);
    defer ctx.deinit();

    const info = ctx.deviceInfo();
    const tel = ctx.memoryTelemetry();
    printOut("=== muse-spark-bf16 hw-bench ===\n", .{});
    printOut("GPU: {s} | RAM: {d:.1} GiB | MaxWorkSet: {d:.1} GiB | Metal4: {d}\n", .{
        info.nameSlice(),
        @as(f64, @floatFromInt(info.memory_size)) / (1024.0 * 1024.0 * 1024.0),
        @as(f64, @floatFromInt(info.max_recommended_working_set_size)) / (1024.0 * 1024.0 * 1024.0),
        info.supports_metal4,
    });
    printOut("Telemetry: metal_alloc={d:.1} MiB | agx_in_use={d:.1} MiB | rss={d:.1} MiB | swap={d:.1} MiB\n", .{
        @as(f64, @floatFromInt(tel.metal_allocated_bytes)) / (1024.0 * 1024.0),
        @as(f64, @floatFromInt(tel.agx_in_use_system_bytes)) / (1024.0 * 1024.0),
        @as(f64, @floatFromInt(tel.task_rss_bytes)) / (1024.0 * 1024.0),
        @as(f64, @floatFromInt(tel.swap_used_bytes)) / (1024.0 * 1024.0),
    });

    // 1. GPU D2D Copy BW (with GPU-striped first-touch)
    {
        const p_copy = try ctx.pipeline("mm_bench_copy_bw");
        defer p_copy.deinit();
        const at = try ctx.argTable(4);
        defer at.deinit();

        const src = try ctx.allocBuf(copy_bytes);
        defer ctx.freeBuf(src);
        const dst = try ctx.allocBuf(copy_bytes);
        defer ctx.freeBuf(dst);
        try ctx.commitResidency();

        try ctx.firstTouchStriped(src, 0x3F803F803F803F80);
        try ctx.firstTouchStriped(dst, 0xA5A5A5A5A5A5A5A5);

        const cparams = TouchParams{ .num_vec = copy_bytes / 16, .seed = 0 };
        var best_gbs: f64 = 0.0;
        for (0..6) |it| {
            try ctx.cmdBegin();
            const p_addr = ctx.pushConstants(TouchParams, &cparams);
            at.setAddr(0, src.gpuAddr());
            at.setAddr(1, dst.gpuAddr());
            at.setAddr(2, p_addr);
            try ctx.encBegin();
            ctx.setPipeline(p_copy);
            ctx.setArgTable(at);
            ctx.dispatchTg(1024, 1, 1, 256, 1, 1);
            ctx.encEnd();
            const t = try ctx.submitAndWait();
            if (it >= 2) {
                const dt_ns = if (t.gpu_end_ns > t.gpu_start_ns) t.gpu_end_ns - t.gpu_start_ns else t.wall_ns;
                const gbs = (2.0 * @as(f64, @floatFromInt(copy_bytes)) / 1e9) / (@as(f64, @floatFromInt(dt_ns)) / 1e9);
                if (gbs > best_gbs) best_gbs = gbs;
            }
        }
        printOut("GPU D2D Copy ({d} MiB, GPU-striped): peak={d:.1} GB/s\n", .{ copy_bytes / (1024 * 1024), best_gbs });
    }

    // 2. NAX BF16 MatMul (4096^3)
    {
        const M: i32 = 4096;
        const N: i32 = 4096;
        const K: i32 = 4096;
        const bA = try ctx.allocBuf(4096 * 4096 * 2);
        defer ctx.freeBuf(bA);
        const bB = try ctx.allocBuf(4096 * 4096 * 2);
        defer ctx.freeBuf(bB);
        const bC = try ctx.allocBuf(4096 * 4096 * 4);
        defer ctx.freeBuf(bC);
        try ctx.commitResidency();
        const at = try ctx.argTable(4);
        defer at.deinit();
        const p = try ctx.pipeline("mm_bench_nax_bf16");
        defer p.deinit();
        const sw = p.simdWidth();
        const mp = MatMulParams{ .M = M, .N = N, .K = K };
        var best_tflops: f64 = 0.0;
        for (0..6) |it| {
            try ctx.cmdBegin();
            const pa = ctx.pushConstants(MatMulParams, &mp);
            at.setAddr(0, bA.gpuAddr());
            at.setAddr(1, bB.gpuAddr());
            at.setAddr(2, bC.gpuAddr());
            at.setAddr(3, pa);
            try ctx.encBegin();
            ctx.setPipeline(p);
            ctx.setArgTable(at);
            ctx.dispatchTg(64, 64, 1, sw * 4, 1, 1);
            ctx.encEnd();
            const t = try ctx.submitAndWait();
            if (it >= 2) {
                const dt_ns = if (t.gpu_end_ns > t.gpu_start_ns) t.gpu_end_ns - t.gpu_start_ns else t.wall_ns;
                const flops: f64 = 2.0 * 4096.0 * 4096.0 * 4096.0;
                const tflops = (flops / 1e12) / (@as(f64, @floatFromInt(dt_ns)) / 1e9);
                if (tflops > best_tflops) best_tflops = tflops;
            }
        }
        printOut("NAX BF16xBF16->FP32 (4096^3): peak={d:.1} TFLOPS\n", .{best_tflops});
    }
}

fn runKernelBench(allocator: Allocator, argv: []const [*:0]const u8) !void {
    _ = argv;
    const mlib = try defaultMetallibPath(allocator);
    defer allocator.free(mlib);

    metal.setQosInteractive();
    var ctx = try metal.Context.init(mlib);
    defer ctx.deinit();
    var ks = try kernels.KernelSet.init(&ctx);
    defer ks.deinit();

    printOut("=== muse-spark-bf16 kernel-bench ===\n", .{});

    // 1. Dense qkvg_proj: [M, 8192] x [17408, 8192]^T (BF16 vs Zip12)
    {
        const N: u32 = 17408;
        const K: u32 = 8192;
        const M_max: u32 = 512;
        const x_buf = try ctx.allocBuf(M_max * K * 2);
        defer ctx.freeBuf(x_buf);
        const y_buf = try ctx.allocBuf(M_max * N * 2);
        defer ctx.freeBuf(y_buf);
        const w_bf16 = try ctx.allocBuf(N * K * 2);
        defer ctx.freeBuf(w_bf16);
        const zlay = bf16_zip12.matrixLayout(N, K);
        const w_zip12 = try ctx.allocBuf(zlay.total_bytes);
        defer ctx.freeBuf(w_zip12);
        try ctx.commitResidency();
        try ctx.firstTouchStriped(x_buf, 0x3F803F803F803F80);
        try ctx.firstTouchStriped(w_bf16, 0x3C003C003C003C00);
        // Compress realistic BF16 weights into Zip12
        const w_u16 = w_bf16.slice(u16);
        for (0..w_u16.len) |idx| w_u16[idx] = @intCast(0x3B80 + (idx % 7) * 0x80 + (idx & 0x7F));
        _ = try bf16_zip12.compressMatrix(w_u16, N, K, w_zip12.slice(u8));

        const bf16_gb: f64 = @as(f64, @floatFromInt(@as(u64, N) * @as(u64, K) * 2)) / 1e9;
        const z12_gb: f64 = @as(f64, @floatFromInt(@as(u64, N) * @as(u64, K) * 3 / 2)) / 1e9;

        for ([_]u32{ 1, 4, 6, 8, 12, 16, 64, 512 }) |M| {
            var best_bf16_us: f64 = 1e18;
            var best_z12_us: f64 = 1e18;
            var best_z12_wall_us: f64 = 1e18;
            for (0..8) |it| {
                ks.rotateArgTable();
                try ctx.cmdBegin();
                try ctx.encBegin();
                ks.dispatchLinearBf16(&ctx, x_buf.gpuAddr(), w_bf16.gpuAddr(), y_buf.gpuAddr(), M, N, K);
                ctx.encEnd();
                const t = try ctx.submitAndWait();
                if (it >= 2) {
                    const us = @as(f64, @floatFromInt(if (t.gpu_end_ns > t.gpu_start_ns) t.gpu_end_ns - t.gpu_start_ns else t.wall_ns)) / 1e3;
                    if (us < best_bf16_us) best_bf16_us = us;
                }
            }
            for (0..8) |it| {
                ks.rotateArgTable();
                try ctx.cmdBegin();
                try ctx.encBegin();
                ks.dispatchLinearZip12(&ctx, x_buf.gpuAddr(), w_zip12.gpuAddr(), y_buf.gpuAddr(), M, N, K);
                ctx.encEnd();
                const t = try ctx.submitAndWait();
                if (it >= 2) {
                    const us = @as(f64, @floatFromInt(if (t.gpu_end_ns > t.gpu_start_ns) t.gpu_end_ns - t.gpu_start_ns else t.wall_ns)) / 1e3;
                    if (us < best_z12_us) best_z12_us = us;
                }
            }
            for (0..8) |it| {
                const tw0 = nowNs();
                ks.rotateArgTable();
                try ctx.cmdBegin();
                try ctx.encBegin();
                ks.dispatchLinearZip12(&ctx, x_buf.gpuAddr(), w_zip12.gpuAddr(), y_buf.gpuAddr(), M, N, K);
                ctx.encEnd();
                try ctx.submitAndWaitFast();
                const w_us = @as(f64, @floatFromInt(nowNs() - tw0)) / 1e3;
                if (it >= 2 and w_us < best_z12_wall_us) best_z12_wall_us = w_us;
            }
            printOut("qkvg [M={d:3}, N=17408, K=8192]: BF16={d:6.1}us ({d:5.1} GB/s) | Zip12_gpu={d:6.1}us ({d:5.1} GB/s) wall={d:6.1}us | x62L={d:5.2}ms\n", .{
                M, best_bf16_us, bf16_gb / (best_bf16_us * 1e-6), best_z12_us, z12_gb / (best_z12_us * 1e-6), best_z12_wall_us, best_z12_wall_us * 62.0 / 1000.0,
            });
        }
    }

    // 2. Router GEMV F32: [B, 8192] x [256, 8192]^T F32
    {
        const E: u32 = 256;
        const K: u32 = 8192;
        const x_buf = try ctx.allocBuf(16 * K * 2);
        defer ctx.freeBuf(x_buf);
        const w_buf = try ctx.allocBuf(E * K * 4);
        defer ctx.freeBuf(w_buf);
        const y_buf = try ctx.allocBuf(16 * E * 4);
        defer ctx.freeBuf(y_buf);
        try ctx.commitResidency();
        try ctx.firstTouchStriped(w_buf, 0x3F0000003F000000);
        for ([_]u32{ 1, 6, 8, 12, 16 }) |B| {
            var best_us: f64 = 1e18;
            for (0..10) |it| {
                ks.rotateArgTable();
                try ctx.cmdBegin();
                try ctx.encBegin();
                ks.dispatchRouterGemvF32(&ctx, x_buf.gpuAddr(), w_buf.gpuAddr(), y_buf.gpuAddr(), B, E, K);
                ctx.encEnd();
                const t = try ctx.submitAndWait();
                if (it >= 3) {
                    const us = @as(f64, @floatFromInt(if (t.gpu_end_ns > t.gpu_start_ns) t.gpu_end_ns - t.gpu_start_ns else t.wall_ns)) / 1e3;
                    if (us < best_us) best_us = us;
                }
            }
            printOut("router [B={d:2}, E=256, K=8192 F32]: {d:6.1}us | x124(l+la)={d:5.2}ms\n", .{ B, best_us, best_us * 124.0 / 1000.0 });
        }
    }

    // 3. MoE Verify Zip11: 14 active experts (69 MiB each = 966 MiB)
    {
        const n_act: u32 = 14;
        const MH: u32 = 4096;
        const MI: u32 = 4096;
        const x_buf = try ctx.allocBuf(16 * MH * 2);
        defer ctx.freeBuf(x_buf);
        const mid_buf = try ctx.allocBuf(16 * 8 * MI * 2);
        defer ctx.freeBuf(mid_buf);
        const out_buf = try ctx.allocBuf(16 * 8 * MH * 2);
        defer ctx.freeBuf(out_buf);
        const offs_buf = try ctx.allocBuf(513 * 4);
        defer ctx.freeBuf(offs_buf);
        const rts_buf = try ctx.allocBuf(16 * 8 * 4);
        defer ctx.freeBuf(rts_buf);
        const act_buf = try ctx.allocBuf(256 * 4);
        defer ctx.freeBuf(act_buf);
        const ptrs_buf = try ctx.allocBuf(256 * @sizeOf(kernels.ExpertAddrEntry));
        defer ctx.freeBuf(ptrs_buf);
        const exp_pool = try ctx.allocBuf(@as(usize, n_act) * bf16_zip11.ZIP11_EXPERT_BYTES);
        defer ctx.freeBuf(exp_pool);
        try ctx.commitResidency();

        // Populate 14 valid Zip11 experts (fast: compress 1 stripe and copy!)
        const raw_s = try allocator.alloc(u16, bf16_zip11.STRIPE_ELEMS);
        defer allocator.free(raw_s);
        for (0..raw_s.len) |idx| raw_s[idx] = @intCast(0x3B80 + (idx % 7) * 0x80 + (idx & 0x7F));
        const one_stripe = try std.heap.c_allocator.alignedAlloc(u8, .@"64", bf16_zip11.ZIP11_STRIPE_BYTES);
        defer std.heap.c_allocator.free(one_stripe);
        _ = try bf16_zip11.compressFullStripe(raw_s, one_stripe);
        const pool_b = exp_pool.slice(u8);
        for (0..n_act * bf16_zip11.ZIP11_TOTAL_STRIPES) |si| {
            @memcpy(pool_b[si * bf16_zip11.ZIP11_STRIPE_BYTES .. (si + 1) * bf16_zip11.ZIP11_STRIPE_BYTES], one_stripe);
        }

        const ptrs = ptrs_buf.slice(kernels.ExpertAddrEntry);
        @memset(ptrs, .{ .gate_up_addr = 0, .down_addr = 0 });
        const acts = act_buf.slice(u32);
        for (0..n_act) |ei| {
            acts[ei] = @intCast(ei);
            const base = exp_pool.gpuAddr() + @as(u64, ei) * bf16_zip11.ZIP11_EXPERT_BYTES;
            ptrs[ei] = .{ .gate_up_addr = base, .down_addr = base + bf16_zip11.ZIP11_GATE_UP_BYTES };
        }

        const gb_total: f64 = @as(f64, @floatFromInt(@as(u64, n_act) * bf16_zip11.ZIP11_EXPERT_BYTES)) / 1e9;
        for ([_]u32{ 1, 2, 4, 6, 8 }) |cnt_per_exp| {
            const offs = offs_buf.slice(u32);
            const rts = rts_buf.slice(u32);
            @memset(offs, 0);
            var cur: u32 = 0;
            for (0..256) |ei| {
                offs[ei] = cur;
                if (ei < n_act) {
                    for (0..cnt_per_exp) |c| {
                        rts[cur] = (cur % (16 * 8));
                        _ = c;
                        cur += 1;
                    }
                }
            }
            offs[256] = cur;
            var best_gu: f64 = 1e18;
            var best_dn: f64 = 1e18;
            for (0..6) |it| {
                ks.rotateArgTable();
                try ctx.cmdBegin();
                try ctx.encBegin();
                ks.dispatchMoeEpVerifyGateUpSwigluZip11(&ctx, x_buf.gpuAddr(), offs_buf.gpuAddr(), rts_buf.gpuAddr(), act_buf.gpuAddr(), ptrs_buf.gpuAddr(), mid_buf.gpuAddr(), .{ .M = 16, .N = MI, .K = MH, .num_active = n_act });
                ctx.encEnd();
                const t = try ctx.submitAndWait();
                if (it >= 2) {
                    const us = @as(f64, @floatFromInt(if (t.gpu_end_ns > t.gpu_start_ns) t.gpu_end_ns - t.gpu_start_ns else t.wall_ns)) / 1e3;
                    if (us < best_gu) best_gu = us;
                }
            }
            for (0..6) |it| {
                ks.rotateArgTable();
                try ctx.cmdBegin();
                try ctx.encBegin();
                ks.dispatchMoeEpVerifyDownZip11(&ctx, mid_buf.gpuAddr(), offs_buf.gpuAddr(), rts_buf.gpuAddr(), act_buf.gpuAddr(), ptrs_buf.gpuAddr(), out_buf.gpuAddr(), .{ .M = 16, .N = MH, .K = MI, .num_active = n_act });
                ctx.encEnd();
                const t = try ctx.submitAndWait();
                if (it >= 2) {
                    const us = @as(f64, @floatFromInt(if (t.gpu_end_ns > t.gpu_start_ns) t.gpu_end_ns - t.gpu_start_ns else t.wall_ns)) / 1e3;
                    if (us < best_dn) best_dn = us;
                }
            }
            const tot = best_gu + best_dn;
            printOut("moe_verify_zip11 [14 exp x cnt={d}]: gu={d:6.1}us dn={d:6.1}us tot={d:6.1}us ({d:5.1} GB/s) | x62L={d:5.2}ms\n", .{
                cnt_per_exp, best_gu, best_dn, tot, gb_total / (tot * 1e-6), tot * 62.0 / 1000.0,
            });
        }
    }
}

// ============================================================================
// M2A File & Arg Helpers
// ============================================================================

fn readEntireFile(allocator: Allocator, path: []const u8) ![]u8 {
    const path_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{path}, 0);
    defer allocator.free(path_z);
    const f = fopen(path_z.ptr, "rb") orelse return error.FileNotFound;
    defer _ = fclose(f);
    if (fseek(f, 0, SEEK_END) != 0) return error.FileReadFailed;
    const sz_l = ftell(f);
    if (sz_l < 0) return error.FileReadFailed;
    if (fseek(f, 0, SEEK_SET) != 0) return error.FileReadFailed;
    const sz: usize = @intCast(sz_l);
    const buf = try allocator.alloc(u8, sz);
    errdefer allocator.free(buf);
    var off: usize = 0;
    while (off < sz) {
        const n = fread(buf.ptr + off, 1, sz - off, f);
        if (n == 0) return error.FileReadFailed;
        off += n;
    }
    return buf;
}

fn writeEntireFile(allocator: Allocator, path: []const u8, bytes: []const u8) !void {
    const path_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{path}, 0);
    defer allocator.free(path_z);
    const f = fopen(path_z.ptr, "wb") orelse return error.FileOpenFailed;
    defer _ = fclose(f);
    var off: usize = 0;
    while (off < bytes.len) {
        const n = fwrite(bytes.ptr + off, 1, bytes.len - off, f);
        if (n == 0) return error.FileWriteFailed;
        off += n;
    }
}

const MslgHeader = extern struct {
    magic: [4]u8 = .{ 'M', 'S', 'L', 'G' },
    version: u32 = 1,
    num_tokens: u32,
    num_eval: u32,
    vocab_size: u32 = constants.VOCAB_SIZE,
};

const CommonCliArgs = struct {
    rank: u32 = 0,
    peer_ip: ?[:0]const u8 = null,
    port: u16 = constants.DEFAULT_RDMA_PORT,
    dev0: ?[:0]const u8 = "auto",
    dev1: ?[:0]const u8 = "auto",
    solo: bool = false,
    model_dir: ?[]const u8 = null,
    num_layers: usize = constants.NUM_LAYERS,
    max_ctx: ?usize = null,
    prefill_chunk: usize = 512,
    load_threads: usize = 16,
    tier1_budget_gib: usize = 0,
    conveyor_slots: usize = constants.EXPERTS_PER_RANK,
    safety_gib: usize = 16,
    prewarm_tier1: bool = true,
    zero_copy_swap: bool = false,
    lfu_admission: bool = false,
    prio_io: bool = false,
    overlap_moe: bool = false,
    grouped_moe_verify: bool = false,
    zip12: bool = false,
    zip11: bool = false,
    zip10: bool = false,
    zip12_dense: bool = false,
    offload_embed: bool = false,
    raw_conveyor: bool = false,
    spec_dflash2: bool = false,
    draft_q4: bool = false,
    draft_dir: ?[]const u8 = null,
    draft_k: usize = speculative.MAX_DRAFT_TOKENS,
    adaptive_k: bool = false,
    bayes_pruner: bool = false,
    adaptive_slot_thresh: f64 = 0.25,
    adaptive_cum_thresh: f64 = 0.08,
    spec_tree: bool = false,
    tree_max_nodes: usize = 8,
    tree_cum_thresh: f64 = 0.18,
    prompt_lookup: bool = false,
    fast_rdma: bool = false,
    lookahead_topk: usize = 3,
    expert_profile_path: ?[]const u8 = null,
    save_expert_profile_path: ?[]const u8 = null,
    zip11_cache_path: ?[]const u8 = null,
    as_json: bool = false,
    out_json: ?[]const u8 = null,

    fn toEngineConfig(self: CommonCliArgs, metallib: [:0]const u8) engine_mod.EngineConfig {
        return self.toEngineConfigForFamily(metallib, .muse_spark);
    }

    fn toEngineConfigForFamily(self: CommonCliArgs, metallib: [:0]const u8, family: model_registry.ModelFamily) engine_mod.EngineConfig {
        const default_ctx: usize = if (family == .kimi_k31) engine_kimi.DEFAULT_KIMI_MAX_CTX else 131072;
        return .{
            .model_dir = self.model_dir,
            .metallib_path = metallib,
            .rank = self.rank,
            .peer_ip = self.peer_ip,
            .rdma_port = self.port,
            .dev0 = self.dev0,
            .dev1 = self.dev1,
            .solo = self.solo,
            .num_layers = self.num_layers,
            .max_ctx = self.max_ctx orelse default_ctx,
            .prefill_chunk = self.prefill_chunk,
            .load_threads = self.load_threads,
            .conveyor_slots = self.conveyor_slots,
            .safety_margin_bytes = self.safety_gib * 1024 * 1024 * 1024,
            .prewarm_tier1 = self.prewarm_tier1,
            .zero_copy_swap = self.zero_copy_swap,
            .lfu_admission = self.lfu_admission,
            .prio_io = self.prio_io,
            .overlap_moe = self.overlap_moe,
            .grouped_moe_verify = self.grouped_moe_verify,
            .zip12 = self.zip12,
            .zip11 = self.zip11,
            .zip10 = self.zip10,
            .zip12_dense = self.zip12_dense,
            .offload_embed = self.offload_embed,
            .raw_conveyor = self.raw_conveyor,
            .spec_dflash2 = self.spec_dflash2,
            .draft_q4 = self.draft_q4,
            .draft_dir = self.draft_dir,
            .draft_k = self.draft_k,
            .adaptive_k = self.adaptive_k,
            .bayes_pruner = self.bayes_pruner,
            .adaptive_slot_thresh = self.adaptive_slot_thresh,
            .adaptive_cum_thresh = self.adaptive_cum_thresh,
            .spec_tree = self.spec_tree,
            .tree_max_nodes = self.tree_max_nodes,
            .tree_cum_thresh = self.tree_cum_thresh,
            .prompt_lookup = self.prompt_lookup,
            .fast_rdma = self.fast_rdma,
            .lookahead_topk = self.lookahead_topk,
            .expert_profile_path = self.expert_profile_path,
            .save_expert_profile_path = self.save_expert_profile_path,
            .zip11_cache_path = self.zip11_cache_path,
            .tier1_budget_bytes = if (self.tier1_budget_gib > 0)
                self.tier1_budget_gib * 1024 * 1024 * 1024
            else if (family == .kimi_k31)
                376 * 1024 * 1024 * 1024
            else
                372 * 1024 * 1024 * 1024,
        };
    }

    fn tryParseCommon(self: *CommonCliArgs, argv: []const [*:0]const u8, i: *usize) !bool {
        const a = std.mem.span(argv[i.*]);
        if (std.mem.eql(u8, a, "--rank") and i.* + 1 < argv.len) {
            i.* += 1;
            self.rank = try std.fmt.parseInt(u32, std.mem.span(argv[i.*]), 10);
            return true;
        } else if (std.mem.eql(u8, a, "--peer") and i.* + 1 < argv.len) {
            i.* += 1;
            self.peer_ip = std.mem.span(argv[i.*]);
            return true;
        } else if (std.mem.eql(u8, a, "--port") and i.* + 1 < argv.len) {
            i.* += 1;
            self.port = try std.fmt.parseInt(u16, std.mem.span(argv[i.*]), 10);
            return true;
        } else if (std.mem.eql(u8, a, "--dev0") and i.* + 1 < argv.len) {
            i.* += 1;
            self.dev0 = std.mem.span(argv[i.*]);
            return true;
        } else if (std.mem.eql(u8, a, "--dev1") and i.* + 1 < argv.len) {
            i.* += 1;
            self.dev1 = std.mem.span(argv[i.*]);
            return true;
        } else if (std.mem.eql(u8, a, "--rails") and i.* + 1 < argv.len) {
            i.* += 1;
            self.dev0 = std.mem.span(argv[i.*]);
            self.dev1 = "auto";
            return true;
        } else if (std.mem.eql(u8, a, "--solo")) {
            self.solo = true;
            return true;
        } else if (std.mem.eql(u8, a, "--model") and i.* + 1 < argv.len) {
            i.* += 1;
            self.model_dir = std.mem.span(argv[i.*]);
            return true;
        } else if (std.mem.eql(u8, a, "--layers") and i.* + 1 < argv.len) {
            i.* += 1;
            self.num_layers = try std.fmt.parseInt(usize, std.mem.span(argv[i.*]), 10);
            return true;
        } else if ((std.mem.eql(u8, a, "--max-ctx") or std.mem.eql(u8, a, "--ctx")) and i.* + 1 < argv.len) {
            i.* += 1;
            self.max_ctx = try std.fmt.parseInt(usize, std.mem.span(argv[i.*]), 10);
            return true;
        } else if (std.mem.eql(u8, a, "--prefill-chunk") and i.* + 1 < argv.len) {
            i.* += 1;
            self.prefill_chunk = try std.fmt.parseInt(usize, std.mem.span(argv[i.*]), 10);
            return true;
        } else if (std.mem.eql(u8, a, "--threads") and i.* + 1 < argv.len) {
            i.* += 1;
            self.load_threads = try std.fmt.parseInt(usize, std.mem.span(argv[i.*]), 10);
            return true;
        } else if (std.mem.eql(u8, a, "--tier1-gib") and i.* + 1 < argv.len) {
            i.* += 1;
            self.tier1_budget_gib = try std.fmt.parseInt(usize, std.mem.span(argv[i.*]), 10);
            return true;
        } else if (std.mem.eql(u8, a, "--conveyor-slots") and i.* + 1 < argv.len) {
            i.* += 1;
            self.conveyor_slots = try std.fmt.parseInt(usize, std.mem.span(argv[i.*]), 10);
            return true;
        } else if (std.mem.eql(u8, a, "--safety-gib") and i.* + 1 < argv.len) {
            i.* += 1;
            self.safety_gib = try std.fmt.parseInt(usize, std.mem.span(argv[i.*]), 10);
            return true;
        } else if (std.mem.eql(u8, a, "--no-prewarm")) {
            self.prewarm_tier1 = false;
            return true;
        } else if (std.mem.eql(u8, a, "--zero-copy-swap")) {
            self.zero_copy_swap = true;
            return true;
        } else if (std.mem.eql(u8, a, "--lfu-admission")) {
            self.lfu_admission = true;
            return true;
        } else if (std.mem.eql(u8, a, "--prio-io")) {
            self.prio_io = true;
            return true;
        } else if (std.mem.eql(u8, a, "--overlap-moe")) {
            self.overlap_moe = true;
            return true;
        } else if (std.mem.eql(u8, a, "--grouped-moe-verify")) {
            self.grouped_moe_verify = true;
            return true;
        } else if (std.mem.eql(u8, a, "--zip12")) {
            self.zip12 = true;
            return true;
        } else if (std.mem.eql(u8, a, "--zip11")) {
            self.zip11 = true;
            return true;
        } else if (std.mem.eql(u8, a, "--zip10")) {
            self.zip10 = true;
            return true;
        } else if (std.mem.eql(u8, a, "--zip12-dense")) {
            self.zip12_dense = true;
            return true;
        } else if (std.mem.eql(u8, a, "--offload-embed")) {
            self.offload_embed = true;
            return true;
        } else if (std.mem.eql(u8, a, "--raw-conveyor")) {
            self.raw_conveyor = true;
            return true;
        } else if (std.mem.eql(u8, a, "--fast-rdma")) {
            self.fast_rdma = true;
            return true;
        } else if (std.mem.eql(u8, a, "--spec") and i.* + 1 < argv.len) {
            i.* += 1;
            const mode = std.mem.span(argv[i.*]);
            if (std.mem.eql(u8, mode, "dflash2")) {
                self.spec_dflash2 = true;
            } else if (std.mem.eql(u8, mode, "off") or std.mem.eql(u8, mode, "none")) {
                self.spec_dflash2 = false;
            } else {
                return error.InvalidSpecMode;
            }
            return true;
        } else if (std.mem.eql(u8, a, "--draft-q4")) {
            self.draft_q4 = true;
            return true;
        } else if (std.mem.eql(u8, a, "--draft-dir") and i.* + 1 < argv.len) {
            i.* += 1;
            self.draft_dir = std.mem.span(argv[i.*]);
            return true;
        } else if (std.mem.eql(u8, a, "--draft-k") and i.* + 1 < argv.len) {
            i.* += 1;
            self.draft_k = try std.fmt.parseInt(usize, std.mem.span(argv[i.*]), 10);
            return true;
        } else if (std.mem.eql(u8, a, "--adaptive-k")) {
            self.adaptive_k = true;
            return true;
        } else if (std.mem.eql(u8, a, "--bayes-pruner")) {
            self.bayes_pruner = true;
            return true;
        } else if (std.mem.eql(u8, a, "--adaptive-slot-thresh") and i.* + 1 < argv.len) {
            i.* += 1;
            self.adaptive_slot_thresh = try std.fmt.parseFloat(f64, std.mem.span(argv[i.*]));
            return true;
        } else if (std.mem.eql(u8, a, "--adaptive-cum-thresh") and i.* + 1 < argv.len) {
            i.* += 1;
            self.adaptive_cum_thresh = try std.fmt.parseFloat(f64, std.mem.span(argv[i.*]));
            return true;
        } else if (std.mem.eql(u8, a, "--spec-tree")) {
            self.spec_tree = true;
            return true;
        } else if (std.mem.eql(u8, a, "--tree-nodes") and i.* + 1 < argv.len) {
            i.* += 1;
            self.tree_max_nodes = try std.fmt.parseInt(usize, std.mem.span(argv[i.*]), 10);
            return true;
        } else if (std.mem.eql(u8, a, "--tree-thresh") and i.* + 1 < argv.len) {
            i.* += 1;
            self.tree_cum_thresh = try std.fmt.parseFloat(f64, std.mem.span(argv[i.*]));
            return true;
        } else if (std.mem.eql(u8, a, "--prompt-lookup")) {
            self.prompt_lookup = true;
            return true;
        } else if (std.mem.eql(u8, a, "--lookahead-topk") and i.* + 1 < argv.len) {
            i.* += 1;
            self.lookahead_topk = try std.fmt.parseInt(usize, std.mem.span(argv[i.*]), 10);
            return true;
        } else if (std.mem.eql(u8, a, "--expert-profile") and i.* + 1 < argv.len) {
            i.* += 1;
            self.expert_profile_path = std.mem.span(argv[i.*]);
            return true;
        } else if (std.mem.eql(u8, a, "--save-expert-profile") and i.* + 1 < argv.len) {
            i.* += 1;
            self.save_expert_profile_path = std.mem.span(argv[i.*]);
            return true;
        } else if (std.mem.eql(u8, a, "--zip11-cache") and i.* + 1 < argv.len) {
            i.* += 1;
            self.zip11_cache_path = std.mem.span(argv[i.*]);
            return true;
        } else if (std.mem.eql(u8, a, "--json")) {
            self.as_json = true;
            return true;
        } else if (std.mem.eql(u8, a, "--out-json") and i.* + 1 < argv.len) {
            i.* += 1;
            self.out_json = std.mem.span(argv[i.*]);
            return true;
        }
        return false;
    }
};

const StreamPrinter = struct {
    tok: *const tokenizer_mod.Tokenizer,
    parser: server.AnyOutputParser,
    allocator: Allocator,
    stdout_stream: bool,
    text_out: std.ArrayList(u8) = .empty,
    reasoning_out: std.ArrayList(u8) = .empty,

    fn onToken(ctx: ?*anyopaque, token_id: u32) void {
        const self: *StreamPrinter = @ptrCast(@alignCast(ctx.?));
        const bytes = self.tok.decodeToken(token_id) orelse "";
        var evs: std.ArrayList(chat_template.OutputEvent) = .empty;
        defer {
            chat_template.freeEvents(self.allocator, &evs);
            evs.deinit(self.allocator);
        }
        _ = self.parser.feedToken(token_id, bytes, &evs) catch return;
        for (evs.items) |ev| {
            switch (ev) {
                .content_delta => |d| {
                    self.text_out.appendSlice(self.allocator, d) catch {};
                    if (self.stdout_stream) _ = std.c.write(1, d.ptr, d.len);
                },
                .reasoning_delta => |d| {
                    self.reasoning_out.appendSlice(self.allocator, d) catch {};
                },
                else => {},
            }
        }
    }

    fn onTokenRaw(ctx: ?*anyopaque, token_id: u32) void {
        const self: *StreamPrinter = @ptrCast(@alignCast(ctx.?));
        if (self.tok.isSpecialToken(token_id)) return;
        const bytes = self.tok.decodeToken(token_id) orelse return;
        self.text_out.appendSlice(self.allocator, bytes) catch {};
        if (self.stdout_stream) _ = std.c.write(1, bytes.ptr, bytes.len);
    }

    fn onTokenAbortable(ctx: ?*anyopaque, token_id: u32) bool {
        onToken(ctx, token_id);
        return true;
    }

    fn onTokenRawAbortable(ctx: ?*anyopaque, token_id: u32) bool {
        onTokenRaw(ctx, token_id);
        return true;
    }
};

// ============================================================================
// M2A Subcommand: `generate`
// ============================================================================

fn runGenerate(allocator: Allocator, argv: []const [*:0]const u8) !void {
    var common = CommonCliArgs{};
    var prompt: []const u8 = "Explain in two concise sentences how dual-node Thunderbolt 5 RDMA accelerates mixture-of-experts inference.";
    var system_prompt: ?[]const u8 = null;
    var raw_mode = false;
    var reasoning_effort: chat_template.ReasoningEffort = .none;
    var max_tokens: usize = 128;
    var sampling = engine_mod.SamplingParams{};
    var explicit_top_p = false;
    var explicit_top_k = false;
    var video_fps: f64 = constants.VIDEO_TARGET_FPS;

    var image_paths: std.ArrayList([]const u8) = .empty;
    defer image_paths.deinit(allocator);
    var video_paths: std.ArrayList([]const u8) = .empty;
    defer video_paths.deinit(allocator);
    var audio_paths: std.ArrayList([]const u8) = .empty;
    defer audio_paths.deinit(allocator);

    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        if (try common.tryParseCommon(argv, &i)) continue;
        const a = std.mem.span(argv[i]);
        if (std.mem.eql(u8, a, "--prompt") and i + 1 < argv.len) {
            i += 1;
            prompt = std.mem.span(argv[i]);
        } else if (std.mem.eql(u8, a, "--system") and i + 1 < argv.len) {
            i += 1;
            system_prompt = std.mem.span(argv[i]);
        } else if (std.mem.eql(u8, a, "--raw")) {
            raw_mode = true;
        } else if ((std.mem.eql(u8, a, "--reasoning") or std.mem.eql(u8, a, "--effort")) and i + 1 < argv.len) {
            i += 1;
            const es = std.mem.span(argv[i]);
            reasoning_effort = if (std.mem.eql(u8, es, "max"))
                .xhigh
            else if (std.mem.eql(u8, es, "off"))
                .none
            else
                try chat_template.ReasoningEffort.fromString(es);
        } else if (std.mem.eql(u8, a, "--max-tokens") and i + 1 < argv.len) {
            i += 1;
            max_tokens = try std.fmt.parseInt(usize, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--temp") and i + 1 < argv.len) {
            i += 1;
            sampling.temperature = try std.fmt.parseFloat(f32, std.mem.span(argv[i]));
        } else if (std.mem.eql(u8, a, "--top-p") and i + 1 < argv.len) {
            i += 1;
            sampling.top_p = try std.fmt.parseFloat(f32, std.mem.span(argv[i]));
            explicit_top_p = true;
        } else if (std.mem.eql(u8, a, "--top-k") and i + 1 < argv.len) {
            i += 1;
            sampling.top_k = try std.fmt.parseInt(u32, std.mem.span(argv[i]), 10);
            explicit_top_k = true;
        } else if (std.mem.eql(u8, a, "--seed") and i + 1 < argv.len) {
            i += 1;
            sampling.seed = try std.fmt.parseInt(u64, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--rep-penalty") and i + 1 < argv.len) {
            i += 1;
            sampling.repetition_penalty = try std.fmt.parseFloat(f32, std.mem.span(argv[i]));
        } else if (std.mem.eql(u8, a, "--image") and i + 1 < argv.len) {
            i += 1;
            try image_paths.append(allocator, std.mem.span(argv[i]));
        } else if (std.mem.eql(u8, a, "--video") and i + 1 < argv.len) {
            i += 1;
            try video_paths.append(allocator, std.mem.span(argv[i]));
        } else if (std.mem.eql(u8, a, "--audio") and i + 1 < argv.len) {
            i += 1;
            try audio_paths.append(allocator, std.mem.span(argv[i]));
        } else if (std.mem.eql(u8, a, "--fps") and i + 1 < argv.len) {
            i += 1;
            video_fps = try std.fmt.parseFloat(f64, std.mem.span(argv[i]));
        }
    }

    const has_media = (image_paths.items.len > 0 or video_paths.items.len > 0 or audio_paths.items.len > 0);
    if (has_media and raw_mode) {
        return error.CannotCombineRawWithMultimodalFlags;
    }

    const model_dir = try shard_locator.resolveModelDir(allocator, common.model_dir);
    defer allocator.free(model_dir);
    const family = model_registry.detectModelFamily(allocator, model_dir);
    if (family == .kimi_k31 and (video_paths.items.len > 0 or audio_paths.items.len > 0)) {
        return error.UnsupportedModality;
    }

    const metallib = try defaultMetallibPath(allocator);
    defer allocator.free(metallib);

    var tok_opt: ?tokenizer_mod.Tokenizer = null;
    defer if (tok_opt) |*t| t.deinit();

    var img_tok_cnt: usize = 0;
    var vid_tok_cnt: usize = 0;
    var vid_frame_cnt: usize = 0;
    var aud_tok_cnt: usize = 0;
    var media_enc_ms: f64 = 0.0;

    var printer: StreamPrinter = undefined;
    var printer_inited = false;
    defer if (printer_inited) {
        printer.parser.deinit();
        printer.text_out.deinit(allocator);
        printer.reasoning_out.deinit(allocator);
    };

    var eng_kimi: ?*engine_kimi.EngineKimi = null;
    defer if (eng_kimi) |e| {
        if (common.rank == 0) e.shutdownCluster();
        e.deinit();
    };
    var eng_muse: ?*engine_mod.Engine = null;
    defer if (eng_muse) |e| {
        if (common.rank == 0) e.shutdownCluster();
        e.deinit();
    };

    var res: engine_mod.GenerateResult = undefined;
    if (family == .kimi_k31) {
        if (!explicit_top_p) sampling.top_p = 0.95;
        if (!explicit_top_k) sampling.top_k = 0;
        const eng = try engine_kimi.EngineKimi.init(allocator, common.toEngineConfigForFamily(metallib, .kimi_k31));
        eng_kimi = eng;

        if (common.rank == 1) {
            try eng.runWorkerLoop();
            return;
        }

        tok_opt = try tokenizer_mod.Tokenizer.initFromModelDir(allocator, model_dir);
        const tok = &tok_opt.?;
        const km = chat_xtml.mapReasoningEffortToKimi(reasoning_effort);
        printer = StreamPrinter{
            .tok = tok,
            .parser = .{ .kimi = chat_xtml.KimiXtmlOutputParser.init(allocator, km.thinking) },
            .allocator = allocator,
            .stdout_stream = !common.as_json,
        };
        printer_inited = true;

        var prompt_tokens: []u32 = &.{};
        var media_embeds: []u16 = &.{};
        defer {
            if (prompt_tokens.len > 0) allocator.free(prompt_tokens);
            if (media_embeds.len > 0) allocator.free(media_embeds);
        }

        if (raw_mode) {
            prompt_tokens = try tok.encode(allocator, prompt, false);
        } else {
            var arena_state = std.heap.ArenaAllocator.init(allocator);
            defer arena_state.deinit();
            const ja = arena_state.allocator();

            var msgs: std.ArrayList(std.json.Value) = .empty;
            if (system_prompt) |sp| {
                var sm: std.json.ObjectMap = .empty;
                try sm.put(ja, "role", .{ .string = "system" });
                try sm.put(ja, "content", .{ .string = sp });
                try msgs.append(ja, .{ .object = sm });
            }

            var um: std.json.ObjectMap = .empty;
            try um.put(ja, "role", .{ .string = "user" });
            if (image_paths.items.len > 0) {
                var parts = std.json.Array.init(ja);
                for (image_paths.items) |ip| {
                    var iu: std.json.ObjectMap = .empty;
                    try iu.put(ja, "url", .{ .string = ip });
                    var p_obj: std.json.ObjectMap = .empty;
                    try p_obj.put(ja, "type", .{ .string = "image_url" });
                    try p_obj.put(ja, "image_url", .{ .object = iu });
                    try parts.append(.{ .object = p_obj });
                }
                var t_obj: std.json.ObjectMap = .empty;
                try t_obj.put(ja, "type", .{ .string = "text" });
                try t_obj.put(ja, "text", .{ .string = prompt });
                try parts.append(.{ .object = t_obj });
                try um.put(ja, "content", .{ .array = parts });
            } else {
                try um.put(ja, "content", .{ .string = prompt });
            }
            try msgs.append(ja, .{ .object = um });

            var rp = try chat_xtml.render(allocator, msgs.items, .{
                .add_generation_prompt = true,
                .thinking = km.thinking,
                .thinking_effort = km.effort_str,
            });
            defer rp.deinit(allocator);

            var enc_imgs: std.ArrayList(kimi_vision.EncodedImage) = .empty;
            defer {
                for (enc_imgs.items) |*im| im.deinit(allocator);
                enc_imgs.deinit(allocator);
            }
            if (rp.attachments.len > 0) {
                const ve = eng.vision_encoder orelse return error.MultimodalNotLoaded;
                const t_enc0 = nowNs();
                for (rp.attachments) |att| {
                    const eim = try ve.encodeImageSource(att.url);
                    img_tok_cnt += eim.num_tokens;
                    try enc_imgs.append(allocator, eim);
                }
                media_enc_ms = @as(f64, @floatFromInt(nowNs() - t_enc0)) / 1e6;
            }
            const prep = try kimi_vision.buildPromptWithEncodedImages(allocator, &rp, tok, enc_imgs.items);
            prompt_tokens = prep.tokens;
            media_embeds = prep.image_embeds_bf16;
        }

        const out = try eng.generateAbortable(
            allocator,
            prompt_tokens,
            if (media_embeds.len > 0) media_embeds else null,
            max_tokens,
            sampling,
            true,
            &printer,
            if (raw_mode) StreamPrinter.onTokenRawAbortable else StreamPrinter.onTokenAbortable,
        );
        res = out.gen;
    } else {
        const eng = try engine_mod.Engine.init(allocator, common.toEngineConfig(metallib));
        eng_muse = eng;

        if (common.rank == 1) {
            try eng.runWorkerLoop();
            return;
        }

        tok_opt = try tokenizer_mod.Tokenizer.initFromModelDir(allocator, model_dir);
        const tok = &tok_opt.?;
        printer = StreamPrinter{
            .tok = tok,
            .parser = .{ .muse = chat_template.OutputParser.init(allocator, null) },
            .allocator = allocator,
            .stdout_stream = !common.as_json,
        };
        printer_inited = true;

        if (has_media) {
            var mm_res = try eng.generateMultimodal(
                allocator,
                tok,
                prompt,
                system_prompt,
                reasoning_effort,
                .{
                    .image_paths = image_paths.items,
                    .video_paths = video_paths.items,
                    .audio_paths = audio_paths.items,
                    .video_fps = video_fps,
                },
                max_tokens,
                sampling,
                &printer,
                StreamPrinter.onToken,
            );
            img_tok_cnt = mm_res.prepared.image_tokens;
            vid_tok_cnt = mm_res.prepared.video_tokens;
            vid_frame_cnt = mm_res.prepared.video_frames;
            aud_tok_cnt = mm_res.prepared.audio_tokens;
            media_enc_ms = mm_res.prepared.media_encode_ms;
            mm_res.prepared.deinit(allocator);
            res = mm_res.gen;
        } else {
            const prompt_tokens = if (raw_mode)
                try tok.encode(allocator, prompt, true)
            else blk: {
                var msgs: [2]chat_template.Message = undefined;
                var nm: usize = 0;
                if (system_prompt) |sp| {
                    msgs[nm] = .{ .role = .system, .content = sp };
                    nm += 1;
                }
                msgs[nm] = .{ .role = .user, .content = prompt };
                nm += 1;
                break :blk try chat_template.formatPromptTokens(allocator, tok, msgs[0..nm], .{
                    .reasoning_effort = reasoning_effort,
                    .add_generation_prompt = true,
                });
            };
            defer allocator.free(prompt_tokens);

            res = try eng.generate(
                allocator,
                prompt_tokens,
                max_tokens,
                sampling,
                &printer,
                if (raw_mode) StreamPrinter.onTokenRaw else StreamPrinter.onToken,
            );
        }
    }
    defer res.deinit(allocator);
    const tok = tok_opt.?;

    if (!common.as_json) {
        if (has_media) {
            printOut("\n\n[generate] media_encode={d:.1} ms (img={d} tok, vid={d} tok/{d} frames, aud={d} tok) | prefill={d} tok ({d:.1} tok/s, TTFT={d:.1} ms) | decode={d} tok ({d:.1} tok/s) | expert_hit_rate={d:.2}%\n", .{
                media_enc_ms,
                img_tok_cnt,
                vid_tok_cnt,
                vid_frame_cnt,
                aud_tok_cnt,
                res.telemetry.prefill_tokens,
                res.telemetry.prefill_tok_s,
                res.telemetry.ttft_ms,
                res.telemetry.decode_tokens,
                res.telemetry.decode_tok_s,
                res.telemetry.expert_hit_rate * 100.0,
            });
        } else {
            printOut("\n\n[generate] prefill={d} tok ({d:.1} tok/s, TTFT={d:.1} ms) | decode={d} tok ({d:.1} tok/s) | expert_hit_rate={d:.2}%\n", .{
                res.telemetry.prefill_tokens,
                res.telemetry.prefill_tok_s,
                res.telemetry.ttft_ms,
                res.telemetry.decode_tokens,
                res.telemetry.decode_tok_s,
                res.telemetry.expert_hit_rate * 100.0,
            });
        }
    }

    if (common.as_json or common.out_json != null) {
        const decoded_full = try tok.decode(allocator, res.tokens, false);
        defer allocator.free(decoded_full);

        var json_buf: std.ArrayList(u8) = .empty;
        defer json_buf.deinit(allocator);

        try json_buf.appendSlice(allocator, "{\n  \"prompt\": ");
        try chat_template.writeJsonString(allocator, &json_buf, prompt);
        try json_buf.appendSlice(allocator, ",\n  \"text\": ");
        try chat_template.writeJsonString(allocator, &json_buf, if (printer.text_out.items.len > 0) printer.text_out.items else decoded_full);
        try json_buf.appendSlice(allocator, ",\n  \"raw_decoded\": ");
        try chat_template.writeJsonString(allocator, &json_buf, decoded_full);
        if (printer.reasoning_out.items.len > 0) {
            try json_buf.appendSlice(allocator, ",\n  \"reasoning\": ");
            try chat_template.writeJsonString(allocator, &json_buf, printer.reasoning_out.items);
        }
        if (has_media) {
            const mm_s = try std.fmt.allocPrint(
                allocator,
                ",\n  \"media_encode_ms\": {d:.3},\n  \"image_tokens\": {d},\n  \"video_tokens\": {d},\n  \"video_frames\": {d},\n  \"audio_tokens\": {d}",
                .{ media_enc_ms, img_tok_cnt, vid_tok_cnt, vid_frame_cnt, aud_tok_cnt },
            );
            defer allocator.free(mm_s);
            try json_buf.appendSlice(allocator, mm_s);
        }
        try json_buf.appendSlice(allocator, ",\n  \"generated_token_count\": ");
        const cnt_s = try std.fmt.allocPrint(allocator, "{d},\n", .{res.tokens.len});
        defer allocator.free(cnt_s);
        try json_buf.appendSlice(allocator, cnt_s);
        try res.telemetry.appendJsonFields(allocator, &json_buf);
        try json_buf.appendSlice(allocator, "\n}\n");

        if (common.out_json) |p| {
            try writeEntireFile(allocator, p, json_buf.items);
        }
        if (common.as_json) {
            _ = std.c.write(1, json_buf.items.ptr, json_buf.items.len);
        }
    }
}

// ============================================================================
// M2A Subcommand: `bench`
// ============================================================================

fn runBench(allocator: Allocator, argv: []const [*:0]const u8) !void {
    var common = CommonCliArgs{};
    var prompt_len: usize = 512;
    var gen_len: usize = 64;
    var custom_prompt: ?[]const u8 = null;

    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        if (try common.tryParseCommon(argv, &i)) continue;
        const a = std.mem.span(argv[i]);
        if (std.mem.eql(u8, a, "--prompt-len") and i + 1 < argv.len) {
            i += 1;
            prompt_len = try std.fmt.parseInt(usize, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--gen-len") and i + 1 < argv.len) {
            i += 1;
            gen_len = try std.fmt.parseInt(usize, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--prompt") and i + 1 < argv.len) {
            i += 1;
            custom_prompt = std.mem.span(argv[i]);
        } else if (std.mem.eql(u8, a, "--out") and i + 1 < argv.len) {
            i += 1;
            common.out_json = std.mem.span(argv[i]);
        }
    }

    const model_dir = try shard_locator.resolveModelDir(allocator, common.model_dir);
    defer allocator.free(model_dir);
    const family = model_registry.detectModelFamily(allocator, model_dir);

    const metallib = try defaultMetallibPath(allocator);
    defer allocator.free(metallib);

    var tok_opt: ?tokenizer_mod.Tokenizer = null;
    defer if (tok_opt) |*t| t.deinit();

    var eng_kimi: ?*engine_kimi.EngineKimi = null;
    defer if (eng_kimi) |e| {
        if (common.rank == 0) e.shutdownCluster();
        e.deinit();
    };
    var eng_muse: ?*engine_mod.Engine = null;
    defer if (eng_muse) |e| {
        if (common.rank == 0) e.shutdownCluster();
        e.deinit();
    };

    var res: engine_mod.GenerateResult = undefined;
    if (family == .kimi_k31) {
        const eng = try engine_kimi.EngineKimi.init(allocator, common.toEngineConfigForFamily(metallib, .kimi_k31));
        eng_kimi = eng;

        if (common.rank == 1) {
            try eng.runWorkerLoop();
            return;
        }

        tok_opt = try tokenizer_mod.Tokenizer.initFromModelDir(allocator, model_dir);
        const tok = &tok_opt.?;
        const base_text = custom_prompt orelse
            "Write a detailed technical explanation of dual-node distributed mixture-of-experts inference across Apple Silicon Mac Studios connected by Thunderbolt 5 RDMA, covering KV caching, rotary embeddings, tensor parallelism, and expert parallelism.";
        const base_tokens = try tok.encode(allocator, base_text, true);
        defer allocator.free(base_tokens);
        constants.assertAlways(base_tokens.len > 0, "base prompt encoded > 0 tokens");

        const prompt_tokens = try allocator.alloc(u32, @max(prompt_len, 1));
        defer allocator.free(prompt_tokens);
        for (0..prompt_tokens.len) |idx| {
            prompt_tokens[idx] = base_tokens[idx % base_tokens.len];
        }

        res = try eng.generate(allocator, prompt_tokens, gen_len, .{ .temperature = 0.0 }, false, null, null);
    } else {
        const eng = try engine_mod.Engine.init(allocator, common.toEngineConfig(metallib));
        eng_muse = eng;

        if (common.rank == 1) {
            try eng.runWorkerLoop();
            return;
        }

        tok_opt = try tokenizer_mod.Tokenizer.initFromModelDir(allocator, model_dir);
        const tok = &tok_opt.?;
        const base_text = custom_prompt orelse
            "Write a detailed technical explanation of dual-node distributed mixture-of-experts inference across Apple Silicon Mac Studios connected by Thunderbolt 5 RDMA, covering KV caching, rotary embeddings, tensor parallelism, and expert parallelism.";
        const base_tokens = try tok.encode(allocator, base_text, true);
        defer allocator.free(base_tokens);
        constants.assertAlways(base_tokens.len > 0, "base prompt encoded > 0 tokens");

        const prompt_tokens = try allocator.alloc(u32, @max(prompt_len, 1));
        defer allocator.free(prompt_tokens);
        for (0..prompt_tokens.len) |idx| {
            prompt_tokens[idx] = base_tokens[idx % base_tokens.len];
        }

        res = try eng.generate(allocator, prompt_tokens, gen_len, .{ .temperature = 0.0 }, null, null);
    }
    defer res.deinit(allocator);
    const tok = tok_opt.?;

    const decoded = try tok.decode(allocator, res.tokens, true);
    defer allocator.free(decoded);

    var json_buf: std.ArrayList(u8) = .empty;
    defer json_buf.deinit(allocator);

    try json_buf.appendSlice(allocator, "{\n");
    try res.telemetry.appendJsonFields(allocator, &json_buf);
    try json_buf.appendSlice(allocator, ",\n  \"sample_output\": ");
    try chat_template.writeJsonString(allocator, &json_buf, decoded);
    try json_buf.appendSlice(allocator, "\n}\n");

    if (common.out_json) |p| {
        try writeEntireFile(allocator, p, json_buf.items);
    }
    if (common.as_json) {
        _ = std.c.write(1, json_buf.items.ptr, json_buf.items.len);
    } else {
        var rails_str_buf: [256]u8 = undefined;
        var rpos: usize = 0;
        const nr = @max(@as(usize, 1), @min(res.telemetry.num_rails, rdma.MAX_RAILS));
        for (0..nr) |ri| {
            if (ri > 0 and rpos + 3 < rails_str_buf.len) {
                @memcpy(rails_str_buf[rpos .. rpos + 3], " + ");
                rpos += 3;
            }
            const rn = res.telemetry.rdma_rails[ri];
            const copy_len = @min(rn.len, rails_str_buf.len - rpos);
            @memcpy(rails_str_buf[rpos .. rpos + copy_len], rn[0..copy_len]);
            rpos += copy_len;
        }
        printOut(
            "=== Magnitude-RDMA BF16 Benchmark ===\n" ++
                "Nodes: {s} + {s} (world={d}) | Rails ({d}): {s}\n" ++
                "Model Tensor Bytes: {d} (>{d} GiB) | Rank0 Wired Peak: {d:.2} GiB | Rank1 Wired Peak: {d:.2} GiB\n" ++
                "Prefill: {d} tok in {d:.1} ms ({d:.2} tok/s) | TTFT: {d:.1} ms\n" ++
                "Decode:  {d} tok ({d:.2} tok/s) | RDMA AllReduce Ops: {d} ({d:.1} ms)\n" ++
                "Expert Hit Rate: {d:.2}% ({d} hits / {d} misses) | SSD Read: {d:.2} GiB\n",
            .{
                res.telemetry.nodes[0],
                res.telemetry.nodes[1],
                res.telemetry.world_size,
                nr,
                rails_str_buf[0..rpos],
                res.telemetry.model_tensor_bytes,
                res.telemetry.model_tensor_bytes / (1024 * 1024 * 1024),
                @as(f64, @floatFromInt(res.telemetry.rank0_peak_wired_bytes)) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(res.telemetry.rank1_peak_wired_bytes)) / (1024.0 * 1024.0 * 1024.0),
                res.telemetry.prefill_tokens,
                res.prefill_ms,
                res.telemetry.prefill_tok_s,
                res.telemetry.ttft_ms,
                res.telemetry.decode_tokens,
                res.telemetry.decode_tok_s,
                res.telemetry.rdma_allreduce_ops,
                res.telemetry.rdma_allreduce_ms_total,
                res.telemetry.expert_hit_rate * 100.0,
                res.telemetry.expert_hits,
                res.telemetry.expert_misses,
                @as(f64, @floatFromInt(res.telemetry.ssd_bytes_read)) / (1024.0 * 1024.0 * 1024.0),
            },
        );
    }
}

// ============================================================================
// M2A Subcommand: `logits`
// ============================================================================

fn runLogits(allocator: Allocator, argv: []const [*:0]const u8) !void {
    var common = CommonCliArgs{};
    var corpus_path: []const u8 = "tools/kld_corpus.txt";
    var out_path: []const u8 = "results/baseline_logits.bin";
    var num_eval: usize = 64;

    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        if (try common.tryParseCommon(argv, &i)) continue;
        const a = std.mem.span(argv[i]);
        if (std.mem.eql(u8, a, "--corpus") and i + 1 < argv.len) {
            i += 1;
            corpus_path = std.mem.span(argv[i]);
        } else if (std.mem.eql(u8, a, "--out") and i + 1 < argv.len) {
            i += 1;
            out_path = std.mem.span(argv[i]);
        } else if (std.mem.eql(u8, a, "--num-eval") and i + 1 < argv.len) {
            i += 1;
            num_eval = try std.fmt.parseInt(usize, std.mem.span(argv[i]), 10);
        }
    }

    const metallib = try defaultMetallibPath(allocator);
    defer allocator.free(metallib);

    var eng = try engine_mod.Engine.init(allocator, common.toEngineConfig(metallib));
    defer eng.deinit();

    if (common.rank == 1) {
        try eng.runWorkerLoop();
        return;
    }
    defer eng.shutdownCluster();

    const corpus_bytes = try readEntireFile(allocator, corpus_path);
    defer allocator.free(corpus_bytes);

    const model_dir = try shard_locator.resolveModelDir(allocator, common.model_dir);
    defer allocator.free(model_dir);

    var tok = try tokenizer_mod.Tokenizer.initFromModelDir(allocator, model_dir);
    defer tok.deinit();

    const tokens = try tok.encode(allocator, corpus_bytes, false);
    defer allocator.free(tokens);
    constants.assertAlways(tokens.len > 0, "corpus produced 0 tokens");

    const T = tokens.len;
    const n_eval = @min(num_eval, @min(T, engine_mod.MAX_EVAL_BATCH));
    const eval_pos = try allocator.alloc(usize, n_eval);
    defer allocator.free(eval_pos);
    const eval_pos_u32 = try allocator.alloc(u32, n_eval);
    defer allocator.free(eval_pos_u32);
    for (0..n_eval) |idx| {
        const p = if (n_eval == 1) T - 1 else (idx * (T - 1)) / (n_eval - 1);
        eval_pos[idx] = p;
        eval_pos_u32[idx] = @intCast(p);
    }

    const t0 = nowNs();
    const logits = try eng.evalLogits(allocator, tokens, eval_pos);
    defer allocator.free(logits);
    const elapsed_s = @as(f64, @floatFromInt(nowNs() - t0)) / 1e9;

    const out_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{out_path}, 0);
    defer allocator.free(out_z);
    const f = fopen(out_z.ptr, "wb") orelse return error.FileOpenFailed;
    defer _ = fclose(f);

    const hdr = MslgHeader{
        .num_tokens = @intCast(T),
        .num_eval = @intCast(n_eval),
    };
    const parts = [_][]const u8{
        std.mem.asBytes(&hdr),
        std.mem.sliceAsBytes(tokens),
        std.mem.sliceAsBytes(eval_pos_u32),
        std.mem.sliceAsBytes(logits),
    };
    for (parts) |bytes| {
        var off: usize = 0;
        while (off < bytes.len) {
            const n = fwrite(bytes.ptr + off, 1, bytes.len - off, f);
            if (n == 0) return error.FileWriteFailed;
            off += n;
        }
    }

    printOut("[logits] Wrote {d} eval positions ({d} tokens, vocab={d}) to {s} in {d:.2}s\n", .{
        n_eval, T, constants.VOCAB_SIZE, out_path, elapsed_s,
    });
}

// ============================================================================
// M2A Subcommand: `kld` (MSLG v1 parity comparison)
// ============================================================================

fn runKld(allocator: Allocator, argv: []const [*:0]const u8) !void {
    var ref_path: []const u8 = "results/ref_logits_true_bf16_4k.bin";
    var test_path: []const u8 = "results/baseline_logits.bin";
    var as_json = false;

    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const a = std.mem.span(argv[i]);
        if (std.mem.eql(u8, a, "--ref") and i + 1 < argv.len) {
            i += 1;
            ref_path = std.mem.span(argv[i]);
        } else if (std.mem.eql(u8, a, "--test") and i + 1 < argv.len) {
            i += 1;
            test_path = std.mem.span(argv[i]);
        } else if (std.mem.eql(u8, a, "--json")) {
            as_json = true;
        }
    }

    const ref_bytes = try readEntireFile(allocator, ref_path);
    defer allocator.free(ref_bytes);
    const test_bytes = try readEntireFile(allocator, test_path);
    defer allocator.free(test_bytes);

    if (ref_bytes.len < @sizeOf(MslgHeader) or test_bytes.len < @sizeOf(MslgHeader)) {
        return error.InvalidMslgFile;
    }

    const ref_hdr = std.mem.bytesToValue(MslgHeader, ref_bytes[0..@sizeOf(MslgHeader)]);
    const test_hdr = std.mem.bytesToValue(MslgHeader, test_bytes[0..@sizeOf(MslgHeader)]);
    if (!std.mem.eql(u8, &ref_hdr.magic, "MSLG") or !std.mem.eql(u8, &test_hdr.magic, "MSLG")) {
        return error.InvalidMslgMagic;
    }
    if (ref_hdr.version != 1 or test_hdr.version != 1) return error.UnsupportedMslgVersion;
    if (ref_hdr.num_tokens != test_hdr.num_tokens or
        ref_hdr.num_eval != test_hdr.num_eval or
        ref_hdr.vocab_size != test_hdr.vocab_size)
    {
        std.debug.print("[kld] Header mismatch: ref=({d},{d},{d}) test=({d},{d},{d})\n", .{
            ref_hdr.num_tokens,  ref_hdr.num_eval,  ref_hdr.vocab_size,
            test_hdr.num_tokens, test_hdr.num_eval, test_hdr.vocab_size,
        });
        return error.MslgShapeMismatch;
    }

    const T: usize = ref_hdr.num_tokens;
    const n_eval: usize = ref_hdr.num_eval;
    const V: usize = ref_hdr.vocab_size;
    const hdr_off = @sizeOf(MslgHeader);
    const tok_off = hdr_off;
    const pos_off = tok_off + T * @sizeOf(u32);
    const log_off = pos_off + n_eval * @sizeOf(u32);
    const expected_bytes = log_off + n_eval * V * @sizeOf(f32);
    if (ref_bytes.len < expected_bytes or test_bytes.len < expected_bytes) {
        return error.TruncatedMslgFile;
    }

    const ref_toks: [*]const u32 = @ptrCast(@alignCast(ref_bytes.ptr + tok_off));
    const test_toks: [*]const u32 = @ptrCast(@alignCast(test_bytes.ptr + tok_off));
    for (0..T) |t_idx| {
        if (ref_toks[t_idx] != test_toks[t_idx]) {
            std.debug.print("[kld] Token mismatch at idx={d}: ref={d} test={d}\n", .{ t_idx, ref_toks[t_idx], test_toks[t_idx] });
            return error.TokenSequenceMismatch;
        }
    }

    const ref_logits: [*]const f32 = @ptrCast(@alignCast(ref_bytes.ptr + log_off));
    const test_logits: [*]const f32 = @ptrCast(@alignCast(test_bytes.ptr + log_off));

    var top1_hits: usize = 0;
    var top5_hits: usize = 0;
    var sum_kld: f64 = 0.0;
    var max_kld: f64 = 0.0;
    var sum_abs_diff: f64 = 0.0;
    var max_abs_diff: f64 = 0.0;

    for (0..n_eval) |m| {
        const r_row = ref_logits[m * V .. (m + 1) * V];
        const t_row = test_logits[m * V .. (m + 1) * V];

        var r_max: f32 = -std.math.inf(f32);
        var r_argmax: usize = 0;
        var t_max: f32 = -std.math.inf(f32);
        var t_argmax: usize = 0;
        var top5_v: [5]f32 = @splat(-std.math.inf(f32));
        var top5_i: [5]usize = @splat(0);

        for (0..V) |v| {
            const rv = r_row[v];
            const tv = t_row[v];
            if (rv > r_max) {
                r_max = rv;
                r_argmax = v;
            }
            if (tv > t_max) {
                t_max = tv;
                t_argmax = v;
            }
            const diff = @abs(@as(f64, rv) - @as(f64, tv));
            sum_abs_diff += diff;
            if (diff > max_abs_diff) max_abs_diff = diff;

            if (tv > top5_v[4]) {
                top5_v[4] = tv;
                top5_i[4] = v;
                var j: usize = 4;
                while (j > 0 and top5_v[j] > top5_v[j - 1]) : (j -= 1) {
                    const tmpv = top5_v[j - 1];
                    const tmpi = top5_i[j - 1];
                    top5_v[j - 1] = top5_v[j];
                    top5_i[j - 1] = top5_i[j];
                    top5_v[j] = tmpv;
                    top5_i[j] = tmpi;
                }
            }
        }

        if (r_argmax == t_argmax) top1_hits += 1;
        for (top5_i) |ti| {
            if (ti == r_argmax) {
                top5_hits += 1;
                break;
            }
        }

        var z_r: f64 = 0.0;
        var z_t: f64 = 0.0;
        for (0..V) |v| {
            z_r += @exp(@as(f64, r_row[v] - r_max));
            z_t += @exp(@as(f64, t_row[v] - t_max));
        }
        const log_zr = @log(z_r) + @as(f64, r_max);
        const log_zt = @log(z_t) + @as(f64, t_max);

        var kld: f64 = 0.0;
        for (0..V) |v| {
            const log_pr = @as(f64, r_row[v]) - log_zr;
            const pr = @exp(log_pr);
            if (pr > 1e-30) {
                const log_pt = @as(f64, t_row[v]) - log_zt;
                kld += pr * (log_pr - log_pt);
            }
        }
        if (kld < 0.0) kld = 0.0;
        sum_kld += kld;
        if (kld > max_kld) max_kld = kld;
    }

    const n_f: f64 = @floatFromInt(n_eval);
    const top1_pct = @as(f64, @floatFromInt(top1_hits)) * 100.0 / n_f;
    const top5_pct = @as(f64, @floatFromInt(top5_hits)) * 100.0 / n_f;
    const mean_kld = sum_kld / n_f;
    const mean_abs = sum_abs_diff / (@as(f64, @floatFromInt(n_eval * V)));

    if (as_json) {
        printOut(
            \\{{
            \\  "num_tokens": {d},
            \\  "num_eval": {d},
            \\  "vocab_size": {d},
            \\  "top1_hits": {d},
            \\  "top1_pct": {d:.2},
            \\  "top5_hits": {d},
            \\  "top5_pct": {d:.2},
            \\  "mean_kld": {e:.6},
            \\  "max_kld": {e:.6},
            \\  "mean_abs_diff": {e:.6},
            \\  "max_abs_diff": {e:.6}
            \\}}
            \\
        , .{ T, n_eval, V, top1_hits, top1_pct, top5_hits, top5_pct, mean_kld, max_kld, mean_abs, max_abs_diff });
    } else {
        printOut(
            "=== MSLG Logit Parity (eval={d}, tokens={d}, vocab={d}) ===\n" ++
                "Top-1: {d}/{d} ({d:.2}%) | Top-5: {d}/{d} ({d:.2}%)\n" ++
                "mean_kld={e:.4} | max_kld={e:.4} | mean_abs={e:.4} | max_abs={e:.4}\n",
            .{ n_eval, T, V, top1_hits, n_eval, top1_pct, top5_hits, n_eval, top5_pct, mean_kld, max_kld, mean_abs, max_abs_diff },
        );
    }
}

const ServeBridge = struct {
    allocator: Allocator,
    eng: *engine_mod.Engine,
    tok: *const tokenizer_mod.Tokenizer,

    fn generate(
        ctx: ?*anyopaque,
        req: *const server.GenerateRequest,
        on_token_ctx: ?*anyopaque,
        on_token: server.TokenCallback,
    ) anyerror!server.GenerateResult {
        const self: *ServeBridge = @ptrCast(@alignCast(ctx.?));
        const sampling = engine_mod.SamplingParams{
            .temperature = req.temperature,
            .top_p = req.top_p,
            .top_k = req.top_k,
            .seed = req.seed orelse 42,
            .repetition_penalty = 1.0,
        };
        const res = try self.eng.runServerGeneration(
            self.allocator,
            self.tok,
            req.prompt,
            req.attachments,
            @intCast(req.max_tokens),
            sampling,
            on_token_ctx,
            on_token,
        );
        return .{
            .prompt_tokens = res.prompt_tokens,
            .completion_tokens = res.completion_tokens,
            .cached_tokens = res.cached_tokens,
            .finish_reason = switch (res.finish_reason) {
                .stop => .stop,
                .length => .length,
                .aborted => .aborted,
            },
        };
    }

    fn telemetryJson(ctx: ?*anyopaque, allocator: Allocator) anyerror![]u8 {
        const self: *ServeBridge = @ptrCast(@alignCast(ctx.?));
        return self.eng.serverTelemetryJson(allocator);
    }

    fn isHealthy(ctx: ?*anyopaque) bool {
        const self: *ServeBridge = @ptrCast(@alignCast(ctx.?));
        if (self.eng.rdma) |*r| {
            return r.isPeerAlive();
        }
        return true;
    }
};

const KimiServeBridge = struct {
    allocator: Allocator,
    eng: *engine_kimi.EngineKimi,
    tok: *const tokenizer_mod.Tokenizer,

    fn generate(
        ctx: ?*anyopaque,
        req: *const server.GenerateRequest,
        on_token_ctx: ?*anyopaque,
        on_token: server.TokenCallback,
    ) anyerror!server.GenerateResult {
        const self: *KimiServeBridge = @ptrCast(@alignCast(ctx.?));
        const sampling = engine_mod.SamplingParams{
            .temperature = req.temperature,
            .top_p = req.top_p,
            .top_k = req.top_k,
            .seed = req.seed orelse 42,
            .repetition_penalty = 1.0,
        };
        const res = try self.eng.runServerGeneration(
            self.allocator,
            self.tok,
            req.kimi_prompt,
            req.prompt,
            req.attachments,
            @intCast(req.max_tokens),
            sampling,
            on_token_ctx,
            on_token,
        );
        return .{
            .prompt_tokens = res.prompt_tokens,
            .completion_tokens = res.completion_tokens,
            .cached_tokens = res.cached_tokens,
            .finish_reason = switch (res.finish) {
                .stop => .stop,
                .length => .length,
                .aborted => .aborted,
            },
        };
    }

    fn telemetryJson(ctx: ?*anyopaque, allocator: Allocator) anyerror![]u8 {
        const self: *KimiServeBridge = @ptrCast(@alignCast(ctx.?));
        return self.eng.serverTelemetryJson(allocator);
    }

    fn isHealthy(ctx: ?*anyopaque) bool {
        const self: *KimiServeBridge = @ptrCast(@alignCast(ctx.?));
        if (self.eng.rdma) |*r| {
            return r.isPeerAlive();
        }
        return true;
    }
};

fn runServe(allocator: Allocator, argv: []const [*:0]const u8) !void {
    var common = CommonCliArgs{};
    var host: []const u8 = "0.0.0.0";
    var http_port: u16 = constants.DEFAULT_HTTP_PORT;
    var api_key: ?[]const u8 = null;
    if (getenv("MAGNITUDE_API_KEY")) |v| {
        const s = std.mem.span(v);
        if (s.len > 0) api_key = s;
    } else if (getenv("MUSE_API_KEY")) |v| {
        const s = std.mem.span(v);
        if (s.len > 0) api_key = s;
    }
    var max_queue_depth: usize = server.DEFAULT_MAX_QUEUE_DEPTH;

    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const a = std.mem.span(argv[i]);
        if (std.mem.eql(u8, a, "--host") and i + 1 < argv.len) {
            i += 1;
            host = std.mem.span(argv[i]);
        } else if (std.mem.eql(u8, a, "--port") and i + 1 < argv.len) {
            i += 1;
            http_port = try std.fmt.parseInt(u16, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--rdma-port") and i + 1 < argv.len) {
            i += 1;
            common.port = try std.fmt.parseInt(u16, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--api-key") and i + 1 < argv.len) {
            i += 1;
            const k = std.mem.span(argv[i]);
            api_key = if (k.len > 0) k else null;
        } else if (std.mem.eql(u8, a, "--max-queue") and i + 1 < argv.len) {
            i += 1;
            max_queue_depth = try std.fmt.parseInt(usize, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--ctx") and i + 1 < argv.len) {
            i += 1;
            common.max_ctx = try std.fmt.parseInt(usize, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--chunk") and i + 1 < argv.len) {
            i += 1;
            common.prefill_chunk = try std.fmt.parseInt(usize, std.mem.span(argv[i]), 10);
        } else {
            _ = try common.tryParseCommon(argv, &i);
        }
    }

    const model_dir = try shard_locator.resolveModelDir(allocator, common.model_dir);
    defer allocator.free(model_dir);
    const family = model_registry.detectModelFamily(allocator, model_dir);

    const metallib = try defaultMetallibPath(allocator);
    defer allocator.free(metallib);

    if (family == .kimi_k31) {
        var eng = try engine_kimi.EngineKimi.init(allocator, common.toEngineConfigForFamily(metallib, .kimi_k31));
        defer eng.deinit();

        if (common.rank == 1) {
            printOut("[rank=1] Ready in Kimi-K3.1-Pro worker loop; waiting for Rank 0 commands...\n", .{});
            try eng.runWorkerLoop();
            printOut("[rank=1] Shutdown complete.\n", .{});
            return;
        }
        defer eng.shutdownCluster();

        var tok = try tokenizer_mod.Tokenizer.initFromModelDir(allocator, model_dir);
        defer tok.deinit();

        var rails_list: std.ArrayList([]const u8) = .empty;
        defer rails_list.deinit(allocator);
        if (eng.rdma) |*r| {
            const n_rails: usize = @intCast(@max(0, r.numRails()));
            for (0..n_rails) |idx| {
                try rails_list.append(allocator, r.railName(@intCast(idx)));
            }
        }

        var bridge = KimiServeBridge{
            .allocator = allocator,
            .eng = eng,
            .tok = &tok,
        };

        const world_size: u32 = if (common.solo) 1 else 2;
        var srv = try server.Server.init(
            allocator,
            .{
                .host = host,
                .port = http_port,
                .api_key = api_key,
                .model_family = .kimi_k31,
                .model_name = "Kimi-K3.1-Pro",
                .precision = "mxfp4_bf16",
                .world_size = world_size,
                .rdma_rails = rails_list.items,
                .max_queue_depth = max_queue_depth,
            },
            .{
                .ctx = &bridge,
                .tokenizer = &tok,
                .ready = true,
                .generate_fn = KimiServeBridge.generate,
                .telemetry_json_fn = KimiServeBridge.telemetryJson,
                .is_healthy_fn = KimiServeBridge.isHealthy,
            },
        );
        defer srv.deinit();

        g_active_server = &srv;
        defer g_active_server = null;
        _ = signal(SIGINT, handleServeSignal);
        _ = signal(SIGTERM, handleServeSignal);

        if (eng.serverTelemetryJson(allocator)) |init_tel| {
            allocator.free(init_tel);
        } else |_| {}

        printOut(
            "[serve] Listening on http://{s}:{d} (model=Kimi-K3.1-Pro, world_size={d}, rails={d}, max_ctx={d})\n",
            .{ host, srv.boundPort(), world_size, rails_list.items.len, eng.max_ctx },
        );
        try srv.run();
        printOut("[serve] Draining active connections and shutting down cluster...\n", .{});
        srv.waitAllConnections();
        printOut("[serve] Shutdown complete.\n", .{});
        return;
    }

    var eng = try engine_mod.Engine.init(allocator, common.toEngineConfig(metallib));
    defer eng.deinit();

    if (common.rank == 1) {
        printOut("[rank=1] Ready in worker loop; waiting for Rank 0 commands...\n", .{});
        try eng.runWorkerLoop();
        printOut("[rank=1] Shutdown complete.\n", .{});
        return;
    }
    defer eng.shutdownCluster();

    var tok = try tokenizer_mod.Tokenizer.initFromModelDir(allocator, model_dir);
    defer tok.deinit();

    var rails_list: std.ArrayList([]const u8) = .empty;
    defer rails_list.deinit(allocator);
    if (eng.rdma) |*r| {
        const n_rails: usize = @intCast(@max(0, r.numRails()));
        for (0..n_rails) |idx| {
            try rails_list.append(allocator, r.railName(@intCast(idx)));
        }
    }

    var bridge = ServeBridge{
        .allocator = allocator,
        .eng = eng,
        .tok = &tok,
    };

    const world_size: u32 = if (common.solo) 1 else 2;
    var srv = try server.Server.init(
        allocator,
        .{
            .host = host,
            .port = http_port,
            .api_key = api_key,
            .model_name = constants.MODEL_NAME,
            .precision = "bfloat16",
            .world_size = world_size,
            .rdma_rails = rails_list.items,
            .max_queue_depth = max_queue_depth,
        },
        .{
            .ctx = &bridge,
            .tokenizer = &tok,
            .ready = true,
            .generate_fn = ServeBridge.generate,
            .telemetry_json_fn = ServeBridge.telemetryJson,
            .is_healthy_fn = ServeBridge.isHealthy,
            .inflight_accepts = &eng.inflight_http_accepts,
        },
    );
    defer srv.deinit();

    g_active_server = &srv;
    defer g_active_server = null;
    _ = signal(SIGINT, handleServeSignal);
    _ = signal(SIGTERM, handleServeSignal);

    // Prime telemetry cache while cluster is idle so /v1/cluster/telemetry never blocks during generation
    if (eng.serverTelemetryJson(allocator)) |init_tel| {
        allocator.free(init_tel);
    } else |_| {}

    printOut(
        "[serve] Listening on http://{s}:{d} (model={s}, world_size={d}, rails={d}, max_ctx={d})\n",
        .{ host, srv.boundPort(), constants.MODEL_NAME, world_size, rails_list.items.len, eng.cfg.max_ctx },
    );
    try srv.run();
    printOut("[serve] Draining active connections and shutting down cluster...\n", .{});
    srv.waitAllConnections();
    printOut("[serve] Shutdown complete.\n", .{});
}

fn runBuildZip11Cache(allocator: Allocator, argv: []const [*:0]const u8) !void {
    var model_dir: ?[]const u8 = null;
    var profile_path: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var rank: u32 = 0;
    var skip_slots: usize = 5900;
    var max_slots: usize = 790;
    var threads: usize = 16;

    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const a = std.mem.span(argv[i]);
        if (std.mem.eql(u8, a, "--model") and i + 1 < argv.len) {
            i += 1;
            model_dir = std.mem.span(argv[i]);
        } else if (std.mem.eql(u8, a, "--expert-profile") and i + 1 < argv.len) {
            i += 1;
            profile_path = std.mem.span(argv[i]);
        } else if (std.mem.eql(u8, a, "--out") and i + 1 < argv.len) {
            i += 1;
            out_path = std.mem.span(argv[i]);
        } else if (std.mem.eql(u8, a, "--rank") and i + 1 < argv.len) {
            i += 1;
            rank = try std.fmt.parseInt(u32, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--skip-slots") and i + 1 < argv.len) {
            i += 1;
            skip_slots = try std.fmt.parseInt(usize, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--max-slots") and i + 1 < argv.len) {
            i += 1;
            max_slots = try std.fmt.parseInt(usize, std.mem.span(argv[i]), 10);
        } else if (std.mem.eql(u8, a, "--threads") and i + 1 < argv.len) {
            i += 1;
            threads = try std.fmt.parseInt(usize, std.mem.span(argv[i]), 10);
        }
    }
    const op = out_path orelse return error.MissingOutPath;
    const pp = profile_path orelse return error.MissingExpertProfile;

    const resolved_dir = try shard_locator.resolveModelDir(allocator, model_dir);
    defer allocator.free(resolved_dir);
    var store = try safetensors.SafetensorsStore.openDir(allocator, resolved_dir);
    defer store.deinit();

    // Load MEXP v1 empirical expert profile
    const MexpHdr = extern struct { magic: [4]u8, version: u32, num_layers: u32, num_experts: u32 };
    const path_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{pp}, 0);
    defer allocator.free(path_z);
    const f = fopen(path_z.ptr, "rb") orelse return error.ExpertProfileOpenFailed;
    defer _ = fclose(f);
    var hdr: MexpHdr = undefined;
    if (fread(@ptrCast(&hdr), 1, @sizeOf(MexpHdr), f) != @sizeOf(MexpHdr)) return error.BadExpertProfile;
    const n_l: usize = constants.NUM_LAYERS;
    const n_e: usize = constants.NUM_EXPERTS;
    const prof_hist = try allocator.alloc(u64, n_l * n_e);
    defer allocator.free(prof_hist);
    if (fread(@ptrCast(prof_hist.ptr), 1, n_l * n_e * @sizeOf(u64), f) != n_l * n_e * @sizeOf(u64)) return error.BadExpertProfile;

    // Reproduce exact per-layer ranking & greedy marginal-gain water-fill for `skip_slots` Tier-1 experts
    const Cand = struct { eid: u16, freq: u64 };
    var ranked: [constants.NUM_LAYERS][constants.EXPERTS_PER_RANK]u16 = undefined;
    for (0..n_l) |l| {
        var cands: [constants.EXPERTS_PER_RANK]Cand = undefined;
        var n_c: usize = 0;
        for (0..n_e) |eid| {
            if (constants.expertOwnerRank(eid) != rank) continue;
            cands[n_c] = .{ .eid = @intCast(eid), .freq = prof_hist[l * n_e + eid] };
            n_c += 1;
        }
        std.mem.sort(Cand, cands[0..n_c], {}, struct {
            fn desc(_: void, a: Cand, b: Cand) bool {
                if (a.freq != b.freq) return a.freq > b.freq;
                return a.eid < b.eid;
            }
        }.desc);
        for (0..n_c) |k| ranked[l][k] = cands[k].eid;
    }

    var counts: [constants.NUM_LAYERS]usize = @splat(24);
    var rem: usize = if (skip_slots > 24 * n_l) skip_slots - 24 * n_l else 0;
    while (rem > 0) {
        var best_l: ?usize = null;
        var best_gain: u64 = 0;
        for (0..n_l) |l| {
            const c = counts[l];
            if (c >= constants.EXPERTS_PER_RANK) continue;
            const g = prof_hist[l * n_e + ranked[l][c]];
            if (best_l == null or g > best_gain) {
                best_gain = g;
                best_l = l;
            }
        }
        const pick = best_l orelse break;
        counts[pick] += 1;
        rem -= 1;
    }

    // Collect all remaining cold experts NOT in the top `skip_slots` water-fill set, sorted by freq desc
    const ColdCand = struct { layer: u16, expert: u16, freq: u64 };
    var cold_list = std.ArrayList(ColdCand).empty;
    defer cold_list.deinit(allocator);
    var total_cold_freq: u64 = 0;
    for (0..n_l) |l| {
        for (counts[l]..constants.EXPERTS_PER_RANK) |rk| {
            const eid = ranked[l][rk];
            const fq = prof_hist[l * n_e + eid];
            total_cold_freq += fq;
            try cold_list.append(allocator, .{ .layer = @intCast(l), .expert = eid, .freq = fq });
        }
    }
    std.mem.sort(ColdCand, cold_list.items, {}, struct {
        fn desc(_: void, a: ColdCand, b: ColdCand) bool {
            if (a.freq != b.freq) return a.freq > b.freq;
            if (a.layer != b.layer) return a.layer < b.layer;
            return a.expert < b.expert;
        }
    }.desc);

    const n_take = @min(max_slots, cold_list.items.len);
    const items = try allocator.alloc(bf16_zip11.ColdExpertItem, n_take);
    defer allocator.free(items);
    var cov_cold: u64 = 0;
    for (0..n_take) |k| {
        items[k] = .{
            .layer = cold_list.items[k].layer,
            .expert = cold_list.items[k].expert,
            .slot = @intCast(k),
        };
        cov_cold += cold_list.items[k].freq;
    }
    const cov_pct = if (total_cold_freq > 0) 100.0 * @as(f64, @floatFromInt(cov_cold)) / @as(f64, @floatFromInt(total_cold_freq)) else 100.0;
    printOut(
        "[build-zip11-cache] rank={d}: skipping {d} Tier-1 experts, caching {d}/{d} hottest cold experts ({d:.2} GiB, {d:.2}% of cold traffic) -> '{s}'\n",
        .{
            rank,
            skip_slots,
            n_take,
            cold_list.items.len,
            @as(f64, @floatFromInt(@as(u64, n_take) * bf16_zip11.ZIP11_EXPERT_BYTES)) / (1024.0 * 1024.0 * 1024.0),
            cov_pct,
            op,
        },
    );
    const t0 = nowNs();
    try bf16_zip11.buildSidecarFile(allocator, &store, rank, items, op, threads);
    const dt_s = @as(f64, @floatFromInt(nowNs() - t0)) / 1e9;
    printOut("[build-zip11-cache] DONE rank={d} in {d:.2}s!\n", .{ rank, dt_s });
}

pub fn main(init: std.process.Init.Minimal) u8 {
    const argv = init.args.vector;
    if (argv.len < 2) {
        std.debug.print(
            \\muse-spark-bf16 ({s})
            \\Usage:
            \\  muse-spark-bf16 cluster       [--json] [--no-peer]
            \\  muse-spark-bf16 inspect-model [--model <dir>] [--json]
            \\  muse-spark-bf16 verify-rdma   --rank <0|1> [--peer <ip>] [--port <p>] [--dev0 <d>] [--dev1 <d>] [--bytes <N>]
            \\  muse-spark-bf16 hw-bench      [--solo] [--bytes <N>]
            \\  muse-spark-bf16 generate      --rank <0|1> [--peer <ip>] [--prompt <text>] [--image <path>] [--video <path>] [--audio <path>] [--fps <f>] [--reasoning <none|low|medium|high|xhigh>] [--max-tokens <N>] [--temp <f>] [--out-json <path>] [--json]
            \\  muse-spark-bf16 bench         --rank <0|1> [--peer <ip>] [--prompt-len <N>] [--gen-len <N>] [--out-json <path>] [--json]
            \\  muse-spark-bf16 logits        --rank <0|1> [--peer <ip>] [--corpus <path>] [--out <path>] [--num-eval <N>]
            \\  muse-spark-bf16 kld           --ref <path> --test <path> [--json]
            \\  muse-spark-bf16 serve         --rank <0|1> [--peer <ip>] [--host <ip>] [--port <N>] [--rdma-port <N>] [--api-key <k>] [--max-queue <N>] [--ctx <N>] [--chunk <N>]
            \\
        , .{constants.MODEL_NAME});
        return 1;
    }

    const allocator = std.heap.c_allocator;
    const cmd = std.mem.span(argv[1]);
    const rest = argv[2..];

    const res: anyerror!void = blk: {
        if (std.mem.eql(u8, cmd, "cluster")) {
            break :blk runCluster(allocator, rest);
        } else if (std.mem.eql(u8, cmd, "inspect-model")) {
            break :blk runInspectModel(allocator, rest);
        } else if (std.mem.eql(u8, cmd, "verify-rdma")) {
            break :blk runVerifyRdma(allocator, rest);
        } else if (std.mem.eql(u8, cmd, "hw-bench")) {
            break :blk runHwBench(allocator, rest);
        } else if (std.mem.eql(u8, cmd, "kernel-bench")) {
            break :blk runKernelBench(allocator, rest);
        } else if (std.mem.eql(u8, cmd, "generate")) {
            break :blk runGenerate(allocator, rest);
        } else if (std.mem.eql(u8, cmd, "bench")) {
            break :blk runBench(allocator, rest);
        } else if (std.mem.eql(u8, cmd, "logits")) {
            break :blk runLogits(allocator, rest);
        } else if (std.mem.eql(u8, cmd, "kld")) {
            break :blk runKld(allocator, rest);
        } else if (std.mem.eql(u8, cmd, "serve")) {
            break :blk runServe(allocator, rest);
        } else if (std.mem.eql(u8, cmd, "build-zip11-cache")) {
            break :blk runBuildZip11Cache(allocator, rest);
        } else {
            std.debug.print("Unknown subcommand: {s}\n", .{cmd});
            return 1;
        }
    };

    res catch |err| {
        std.debug.print("[{s}] FAILED: {s}\n", .{ cmd, @errorName(err) });
        return 1;
    };
    return 0;
}

test {
    _ = constants;
    _ = rdma;
    _ = metal;
    _ = arena;
    _ = safetensors;
    _ = cluster;
    _ = shard_locator;
    _ = tier_bank;
    _ = kernels;
    _ = kv_cache;
    _ = speculative;
    _ = bf16_zip12;
    _ = bf16_zip11;
    _ = bf16_zip10;
    _ = engine_mod;
    _ = tokenizer_mod;
    _ = chat_template;
    _ = model_registry;
    _ = chat_xtml;
    _ = kimi_vision;
    _ = engine_kimi;
    _ = mm_mod;
    _ = server;
}
