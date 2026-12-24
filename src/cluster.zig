const std = @import("std");
const constants = @import("constants.zig");
const rdma = @import("rdma.zig");
const metal = @import("metal.zig");

const Allocator = std.mem.Allocator;

extern "c" fn gethostname(name: [*]u8, namelen: usize) c_int;
extern "c" fn sysctlbyname(name: [*:0]const u8, oldp: ?*anyopaque, oldlenp: *usize, newp: ?*anyopaque, newlen: usize) c_int;

const Statvfs = extern struct {
    f_bsize: c_ulong,
    f_frsize: c_ulong,
    f_blocks: u32,
    f_bfree: u32,
    f_bavail: u32,
    f_files: u32,
    f_ffree: u32,
    f_favail: u32,
    f_fsid: c_ulong,
    f_flag: c_ulong,
    f_namemax: c_ulong,
};
extern "c" fn statvfs(path: [*:0]const u8, buf: *Statvfs) c_int;

const SockaddrIn = extern struct {
    sin_len: u8,
    sin_family: u8,
    sin_port: u16,
    sin_addr: u32,
    sin_zero: [8]u8,
};

const Ifaddrs = extern struct {
    ifa_next: ?*Ifaddrs,
    ifa_name: ?[*:0]const u8,
    ifa_flags: c_uint,
    ifa_addr: ?*const SockaddrIn,
    ifa_netmask: ?*const anyopaque,
    ifa_dstaddr: ?*const anyopaque,
    ifa_data: ?*const anyopaque,
};
extern "c" fn getifaddrs(ifap: *?*Ifaddrs) c_int;
extern "c" fn freeifaddrs(ifa: *Ifaddrs) void;

const CFile = opaque {};
extern "c" fn popen(command: [*:0]const u8, mode: [*:0]const u8) ?*CFile;
extern "c" fn pclose(stream: *CFile) c_int;
extern "c" fn fread(ptr: [*]u8, size: usize, nmemb: usize, stream: *CFile) usize;
extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*CFile;
extern "c" fn fclose(stream: *CFile) c_int;

pub const NodeNetIf = struct {
    name: [32]u8 = @splat(0),
    ipv4: [32]u8 = @splat(0),

    pub fn nameSlice(self: *const NodeNetIf) []const u8 {
        return std.mem.sliceTo(&self.name, 0);
    }
    pub fn ipv4Slice(self: *const NodeNetIf) []const u8 {
        return std.mem.sliceTo(&self.ipv4, 0);
    }
};

pub const HostHint = struct {
    rank: u32,
    ssh_host: []u8,
    lan_ip: []u8,
    tb5_ips: [2][]u8,
    memory_budget_gb: f64 = 440.0,
};

pub const ConflictEntry = struct {
    host: []const u8,
    process: []const u8,
};

pub const ClusterReport = struct {
    local_hostname: []u8,
    local_rank: u32 = 0,
    phys_ram_bytes: u64 = 0,
    node_budget_bytes: usize = constants.NODE_RAM_BUDGET_BYTES,
    cpu_cores: u32 = 0,
    disk_total_bytes: u64 = 0,
    disk_free_bytes: u64 = 0,
    rdma_devices: std.ArrayList(rdma.RdmaDeviceInfo) = .empty,
    tb5_interfaces: std.ArrayList(NodeNetIf) = .empty,
    lan_ip: []u8,
    peer_host: []u8,
    peer_ssh_reachable: bool = false,
    peer_hostname: []u8,
    peer_ram_bytes: u64 = 0,
    peer_disk_free_bytes: u64 = 0,
    peer_rdma_active: std.ArrayList([]u8) = .empty,
    gateway_bottom_gb: f64 = 460.0,
    gateway_tops_gb: f64 = 460.0,
    conflicts: std.ArrayList(ConflictEntry) = .empty,

    pub fn deinit(self: *ClusterReport, allocator: Allocator) void {
        allocator.free(self.local_hostname);
        allocator.free(self.lan_ip);
        allocator.free(self.peer_host);
        allocator.free(self.peer_hostname);
        self.rdma_devices.deinit(allocator);
        self.tb5_interfaces.deinit(allocator);
        for (self.peer_rdma_active.items) |s| allocator.free(s);
        self.peer_rdma_active.deinit(allocator);
        self.conflicts.deinit(allocator);
    }

    pub fn activeLocalRailsCount(self: *const ClusterReport) usize {
        var c: usize = 0;
        for (self.rdma_devices.items) |d| {
            if (d.is_active != 0 and d.has_ipv4_gid != 0) c += 1;
        }
        return c;
    }
};

fn copyToFixed(comptime N: usize, dst: *[N]u8, src: []const u8) void {
    @memset(dst, 0);
    const n = @min(N - 1, src.len);
    @memcpy(dst[0..n], src[0..n]);
}

fn readSysctlU64(name: [*:0]const u8) u64 {
    var val: u64 = 0;
    var sz: usize = @sizeOf(u64);
    if (sysctlbyname(name, &val, &sz, null, 0) == 0) return val;
    return 0;
}

fn readSysctlU32(name: [*:0]const u8) u32 {
    var val: u32 = 0;
    var sz: usize = @sizeOf(u32);
    if (sysctlbyname(name, &val, &sz, null, 0) == 0) return val;
    return 0;
}

fn runShellCapture(allocator: Allocator, cmd_z: [*:0]const u8) ?[]u8 {
    const f = popen(cmd_z, "r") orelse return null;
    var out: std.ArrayList(u8) = .empty;
    var buf: [1024]u8 = undefined;
    while (true) {
        const n = fread(&buf, 1, buf.len, f);
        if (n == 0) break;
        out.appendSlice(allocator, buf[0..n]) catch {
            _ = pclose(f);
            out.deinit(allocator);
            return null;
        };
    }
    const status = pclose(f);
    if (status != 0) {
        out.deinit(allocator);
        return null;
    }
    return out.toOwnedSlice(allocator) catch {
        out.deinit(allocator);
        return null;
    };
}

fn readSmallFileIfExists(allocator: Allocator, path_z: [*:0]const u8) ?[]u8 {
    const f = fopen(path_z, "rb") orelse return null;
    defer _ = fclose(f);
    var out: std.ArrayList(u8) = .empty;
    var buf: [4096]u8 = undefined;
    while (true) {
        const n = fread(&buf, 1, buf.len, f);
        if (n == 0) break;
        out.appendSlice(allocator, buf[0..n]) catch {
            out.deinit(allocator);
            return null;
        };
    }
    return out.toOwnedSlice(allocator) catch {
        out.deinit(allocator);
        return null;
    };
}

pub const GatewayHostHints = struct {
    bottom_memory_gb: f64 = 460.0,
    tops_memory_gb: f64 = 460.0,
    tops_ssh_host: []const u8 = "mac-rank1",
};

/// Parses optional `cluster.toml` host budget hints (`[hosts.rank0]`/`[hosts.bottom]`, `[hosts.rank1]`/`[hosts.tops]`, `memory_gb`).
pub fn parseGatewayTomlHints(toml_text: []const u8) GatewayHostHints {
    var hints = GatewayHostHints{};
    var section: enum { none, bottom, tops } = .none;

    var lines = std.mem.splitScalar(u8, toml_text, '\n');
    while (lines.next()) |raw_line| {
        const hash_idx = std.mem.indexOfScalar(u8, raw_line, '#') orelse raw_line.len;
        const line = std.mem.trim(u8, raw_line[0..hash_idx], " \t\r");
        if (line.len == 0) continue;

        if (line[0] == '[' and line[line.len - 1] == ']') {
            if (std.mem.eql(u8, line, "[hosts.bottom]")) {
                section = .bottom;
            } else if (std.mem.eql(u8, line, "[hosts.tops]")) {
                section = .tops;
            } else {
                section = .none;
            }
            continue;
        }

        if (section != .none) {
            if (std.mem.indexOfScalar(u8, line, '=')) |eq| {
                const k = std.mem.trim(u8, line[0..eq], " \t");
                const v = std.mem.trim(u8, line[eq + 1 ..], " \t");
                if (std.mem.eql(u8, k, "memory_gb")) {
                    if (std.fmt.parseFloat(f64, v)) |gb| {
                        if (section == .bottom) hints.bottom_memory_gb = gb;
                        if (section == .tops) hints.tops_memory_gb = gb;
                    } else |_| {}
                }
            }
        }
    }
    return hints;
}

pub const HostfileConfig = struct {
    rank0_ip: ?[]u8 = null,
    rank1_ssh: ?[]u8 = null,
    node_budget_gb: ?f64 = null,

    pub fn deinit(self: *HostfileConfig, allocator: Allocator) void {
        if (self.rank0_ip) |s| allocator.free(s);
        if (self.rank1_ssh) |s| allocator.free(s);
    }
};

/// Parses optional `hostfile.json` overrides (`rank0_ip`, `rank1_ssh`, `node_budget_gb`).
pub fn parseHostfileJson(allocator: Allocator, json_bytes: []const u8) !HostfileConfig {
    var cfg = HostfileConfig{};
    errdefer cfg.deinit(allocator);

    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidHostfile;

    if (parsed.value.object.get("rank0_ip")) |v| {
        if (v == .string) cfg.rank0_ip = try allocator.dupe(u8, v.string);
    }
    if (parsed.value.object.get("rank1_ssh")) |v| {
        if (v == .string) cfg.rank1_ssh = try allocator.dupe(u8, v.string);
    }
    if (parsed.value.object.get("node_budget_gb")) |v| {
        switch (v) {
            .float => |f| cfg.node_budget_gb = f,
            .integer => |i| cfg.node_budget_gb = @floatFromInt(i),
            else => {},
        }
    }
    return cfg;
}

/// Computes safe per-node RAM budget capped strictly at `<= 440 GiB`.
pub fn clampNodeBudgetBytes(requested_gb: f64) usize {
    const req_bytes: usize = @intFromFloat(@max(0.0, requested_gb) * 1024.0 * 1024.0 * 1024.0);
    return @min(req_bytes, constants.NODE_RAM_BUDGET_BYTES);
}

fn checkLocalConflict(allocator: Allocator, proc_name: []const u8) bool {
    const cmd_z = std.fmt.allocPrintSentinel(allocator, "pgrep -f '(^|/){s}([[:space:]]|$)' >/dev/null 2>&1", .{proc_name}, 0) catch return false;
    defer allocator.free(cmd_z);
    const f = popen(cmd_z.ptr, "r") orelse return false;
    const rc = pclose(f);
    return rc == 0;
}

fn checkRemoteConflict(allocator: Allocator, ssh_host: []const u8, proc_name: []const u8) bool {
    const cmd_z = std.fmt.allocPrintSentinel(
        allocator,
        "ssh -o BatchMode=yes -o ConnectTimeout=3 {s} \"pgrep -f '(^|/){s}([[:space:]]|$)' >/dev/null 2>&1\"",
        .{ ssh_host, proc_name },
        0,
    ) catch return false;
    defer allocator.free(cmd_z);
    const f = popen(cmd_z.ptr, "r") orelse return false;
    const rc = pclose(f);
    return rc == 0;
}

pub fn discover(allocator: Allocator, probe_peer: bool) !ClusterReport {
    var hn_buf: [256]u8 = @splat(0);
    _ = gethostname(&hn_buf, hn_buf.len);
    const hn_slice = std.mem.sliceTo(&hn_buf, 0);

    const env_peer = std.c.getenv("PEER_HOST");
    const default_peer: []const u8 = if (env_peer) |p| std.mem.span(p) else "mac-rank1";
    var report = ClusterReport{
        .local_hostname = try allocator.dupe(u8, hn_slice),
        .lan_ip = try allocator.dupe(u8, ""),
        .peer_host = try allocator.dupe(u8, default_peer),
        .peer_hostname = try allocator.dupe(u8, ""),
    };
    errdefer report.deinit(allocator);

    report.local_rank = if (std.mem.indexOf(u8, hn_slice, "tops") != null) 1 else 0;
    report.phys_ram_bytes = readSysctlU64("hw.memsize");
    report.cpu_cores = readSysctlU32("hw.ncpu");

    var sv: Statvfs = undefined;
    if (statvfs("/", &sv) == 0) {
        const bsz: u64 = @intCast(sv.f_frsize);
        report.disk_total_bytes = @as(u64, sv.f_blocks) * bsz;
        report.disk_free_bytes = @as(u64, sv.f_bavail) * bsz;
    }

    // Read optional cluster.toml hints if present
    if (readSmallFileIfExists(allocator, constants.CLUSTER_CONFIG_TOML)) |toml_bytes| {
        defer allocator.free(toml_bytes);
        const hints = parseGatewayTomlHints(toml_bytes);
        report.gateway_bottom_gb = hints.bottom_memory_gb;
        report.gateway_tops_gb = hints.tops_memory_gb;
    }

    // Read optional hostfile.json hints
    if (readSmallFileIfExists(allocator, "hostfile.json")) |hf_bytes| {
        defer allocator.free(hf_bytes);
        if (parseHostfileJson(allocator, hf_bytes)) |*hf_const| {
            var hf = hf_const.*;
            defer hf.deinit(allocator);
            if (hf.rank1_ssh) |s| {
                allocator.free(report.peer_host);
                report.peer_host = try allocator.dupe(u8, s);
            }
            if (hf.node_budget_gb) |gb| {
                report.node_budget_bytes = clampNodeBudgetBytes(gb);
            }
        } else |_| {}
    }

    // Discover RDMA devices directly from librdma.dylib
    var devs_buf: [16]rdma.RdmaDeviceInfo = undefined;
    if (rdma.discoverDevices(&devs_buf)) |found| {
        for (found) |d| {
            try report.rdma_devices.append(allocator, d);
        }
    } else |_| {}

    // Discover local TB5 & LAN IPv4 interfaces via getifaddrs
    var ifa_head: ?*Ifaddrs = null;
    if (getifaddrs(&ifa_head) == 0 and ifa_head != null) {
        defer freeifaddrs(ifa_head.?);
        var cur = ifa_head;
        while (cur) |ifa| : (cur = ifa.ifa_next) {
            const name_z = ifa.ifa_name orelse continue;
            const addr = ifa.ifa_addr orelse continue;
            if (addr.sin_family != 2) continue; // AF_INET = 2 on macOS
            const ip_bytes: [4]u8 = @bitCast(addr.sin_addr);
            var ip_buf: [32]u8 = @splat(0);
            const ip_str = std.fmt.bufPrint(&ip_buf, "{d}.{d}.{d}.{d}", .{
                ip_bytes[0], ip_bytes[1], ip_bytes[2], ip_bytes[3],
            }) catch continue;
            const ifname = std.mem.span(name_z);
            if (std.mem.startsWith(u8, ip_str, "192.168.0.") or
                std.mem.eql(u8, ifname, "en13") or
                std.mem.eql(u8, ifname, "en4"))
            {
                var ni = NodeNetIf{};
                copyToFixed(32, &ni.name, ifname);
                copyToFixed(32, &ni.ipv4, ip_str);
                try report.tb5_interfaces.append(allocator, ni);
            } else if (std.mem.eql(u8, ifname, "en0") and report.lan_ip.len == 0) {
                allocator.free(report.lan_ip);
                report.lan_ip = try allocator.dupe(u8, ip_str);
            }
        }
    }

    // Conflict detection on local node
    for (constants.CONFLICT_PROCESSES) |proc| {
        if (checkLocalConflict(allocator, proc)) {
            try report.conflicts.append(allocator, .{ .host = "local", .process = proc });
        }
    }

    // Probe peer over SSH (default: mac-rank1 or PEER_HOST)
    if (probe_peer) {
        const cmd_z = try std.fmt.allocPrintSentinel(
            allocator,
            "ssh -o BatchMode=yes -o ConnectTimeout=3 {s} " ++
                "\"hostname && sysctl -n hw.memsize && df -k / | tail -n 1 | awk '{{print \\$4}}' && ibv_devinfo 2>/dev/null | awk '/hca_id:/{{h=\\$2}} /PORT_ACTIVE/{{print h}}'\"",
            .{report.peer_host},
            0,
        );
        defer allocator.free(cmd_z);
        if (runShellCapture(allocator, cmd_z.ptr)) |out| {
            defer allocator.free(out);
            report.peer_ssh_reachable = true;
            var it = std.mem.splitScalar(u8, out, '\n');
            if (it.next()) |h_line| {
                const trimmed = std.mem.trim(u8, h_line, " \t\r");
                if (trimmed.len > 0) {
                    allocator.free(report.peer_hostname);
                    report.peer_hostname = try allocator.dupe(u8, trimmed);
                }
            }
            if (it.next()) |ram_line| {
                const trimmed = std.mem.trim(u8, ram_line, " \t\r");
                report.peer_ram_bytes = std.fmt.parseInt(u64, trimmed, 10) catch 0;
            }
            if (it.next()) |df_line| {
                const trimmed = std.mem.trim(u8, df_line, " \t\r");
                const kb = std.fmt.parseInt(u64, trimmed, 10) catch 0;
                report.peer_disk_free_bytes = kb * 1024;
            }
            while (it.next()) |rdma_line| {
                const trimmed = std.mem.trim(u8, rdma_line, " \t\r");
                if (trimmed.len > 0) {
                    try report.peer_rdma_active.append(allocator, try allocator.dupe(u8, trimmed));
                }
            }

            for (constants.CONFLICT_PROCESSES) |proc| {
                if (checkRemoteConflict(allocator, report.peer_host, proc)) {
                    try report.conflicts.append(allocator, .{ .host = report.peer_host, .process = proc });
                }
            }
        }
    }

    return report;
}

// ============================================================================
// Unit Tests
// ============================================================================

test "cluster toml hints parsing and 440 GiB budget cap" {
    const sample =
        \\[hosts.bottom]
        \\memory_gb = 460.0
        \\gpu_budget = 1.0
        \\
        \\[hosts.tops]
        \\memory_gb = 450.0
    ;
    const hints = parseGatewayTomlHints(sample);
    try std.testing.expectEqual(@as(f64, 460.0), hints.bottom_memory_gb);
    try std.testing.expectEqual(@as(f64, 450.0), hints.tops_memory_gb);
    try std.testing.expectEqual(constants.NODE_RAM_BUDGET_BYTES, clampNodeBudgetBytes(460.0));
    try std.testing.expectEqual(@as(usize, 300 * 1024 * 1024 * 1024), clampNodeBudgetBytes(300.0));
}

test "hostfile.json parsing" {
    const allocator = std.heap.c_allocator;
    const json = "{\"rank0_ip\":\"192.168.0.1\",\"rank1_ssh\":\"mac-rank1\",\"node_budget_gb\":440}";
    var cfg = try parseHostfileJson(allocator, json);
    defer cfg.deinit(allocator);
    try std.testing.expectEqualStrings("192.168.0.1", cfg.rank0_ip.?);
    try std.testing.expectEqualStrings("mac-rank1", cfg.rank1_ssh.?);
    try std.testing.expectEqual(@as(f64, 440.0), cfg.node_budget_gb.?);
}
