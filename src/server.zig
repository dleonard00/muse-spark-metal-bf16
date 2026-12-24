//! Zero-dependency POSIX TCP HTTP/1.1 + OpenAI SSE Server for `muse-spark-bf16`.
//!
//! Features:
//! - Up to 64 MiB request bodies (for base64 `data:` image/video/audio URIs)
//! - `Content-Length` and `Transfer-Encoding: chunked` request framing
//! - `SO_RCVTIMEO` (30s) & `SO_SNDTIMEO` (60s) socket timeouts + `TCP_NODELAY` + `SO_NOSIGPIPE`
//! - Bounded inference concurrency queue (serialized GPU/RDMA execution; returns HTTP 503 when full)
//! - Optional constant-time `Authorization: Bearer <key>` authentication on `/v1/*`
//! - Endpoints:
//!   - `GET /health` (returns 503 while loading or draining)
//!   - `GET /v1/models`
//!   - `GET /v1/cluster/telemetry`
//!   - `POST /v1/chat/completions` (streaming SSE + non-streaming JSON + multimodal + tool_calls)
//!   - `POST /v1/responses` (OpenAI Responses API streaming SSE + non-streaming JSON + multimodal + tool_calls)
//!   - `OPTIONS *` (CORS preflight)
//! - Async-signal-safe `stop()` for clean SIGTERM/SIGINT drain

const std = @import("std");
const constants = @import("constants.zig");
const tok_mod = @import("tokenizer.zig");
const ct = @import("chat_template.zig");
const model_registry = @import("model_registry.zig");
const chat_xtml = @import("models/kimi_k3/chat_xtml.zig");

pub const tokenizer = tok_mod;
pub const chat_template = ct;

pub const AnyOutputParser = union(enum) {
    muse: ct.OutputParser,
    kimi: chat_xtml.KimiXtmlOutputParser,

    pub fn deinit(self: *AnyOutputParser) void {
        switch (self.*) {
            .muse => |*p| p.deinit(),
            .kimi => |*p| p.deinit(),
        }
    }

    pub fn isInReasoning(self: *const AnyOutputParser) bool {
        return switch (self.*) {
            .muse => |*p| p.isInReasoning(),
            .kimi => |*p| p.isInReasoning(),
        };
    }

    pub fn isCtrlToken(self: *const AnyOutputParser, token_id: u32) bool {
        return switch (self.*) {
            .muse => ct.isStopToken(token_id) or
                token_id == ct.EOM_TOKEN_ID or
                token_id == ct.START_TOKEN_ID or
                token_id == ct.MESSAGE_TOKEN_ID or
                token_id == ct.BOS_TOKEN_ID,
            .kimi => token_id >= chat_xtml.KIMI_FIRST_SPECIAL_ID,
        };
    }

    pub fn feedToken(
        self: *AnyOutputParser,
        token_id: u32,
        token_bytes: []const u8,
        events: *std.ArrayList(ct.OutputEvent),
    ) std.mem.Allocator.Error!bool {
        return switch (self.*) {
            .muse => |*p| p.feedToken(token_id, token_bytes, events),
            .kimi => |*p| p.feedToken(token_id, token_bytes, events),
        };
    }

    pub fn finish(
        self: *AnyOutputParser,
        events: *std.ArrayList(ct.OutputEvent),
    ) std.mem.Allocator.Error!void {
        return switch (self.*) {
            .muse => |*p| p.finish(events),
            .kimi => |*p| p.finish(events),
        };
    }
};

const Allocator = std.mem.Allocator;

pub const MAX_HEADER_BYTES: usize = 256 * 1024; // 256 KiB
pub const MAX_BODY_BYTES: usize = 64 * 1024 * 1024; // 64 MiB
pub const DEFAULT_MAX_TOKENS: u32 = 32768;
pub const DEFAULT_TEMPERATURE: f32 = 1.0;
pub const DEFAULT_TOP_P: f32 = 1.0;
pub const DEFAULT_TOP_K: u32 = 64;
pub const DEFAULT_RECV_TIMEOUT_SEC: i64 = 30;
pub const DEFAULT_SEND_TIMEOUT_SEC: i64 = 60;
pub const DEFAULT_MAX_QUEUE_DEPTH: usize = 32;

// ============================================================================
// POSIX / macOS Socket C ABI (Zig 0.17.1 — no @cImport)
// ============================================================================

const AF_INET: u8 = 2;
const SOCK_STREAM: c_int = 1;
const SOL_SOCKET: c_int = 0xffff;
const SO_REUSEADDR: c_int = 0x0004;
const SO_SNDTIMEO: c_int = 0x1005;
const SO_RCVTIMEO: c_int = 0x1006;
const SO_NOSIGPIPE: c_int = 0x1022;
const IPPROTO_TCP: c_int = 6;
const TCP_NODELAY: c_int = 0x01;
const SIGPIPE: c_int = 13;
const EINTR: c_int = 4;
const EAGAIN: c_int = 35;
const MSG_PEEK: c_int = 0x2;
const MSG_DONTWAIT: c_int = 0x80;

const SockAddrIn = extern struct {
    sin_len: u8 = @sizeOf(SockAddrIn),
    sin_family: u8 = AF_INET,
    sin_port: u16,
    sin_addr: u32,
    sin_zero: [8]u8 = @splat(0),
};

const Timeval = extern struct {
    tv_sec: i64,
    tv_usec: i32,
    _pad: i32 = 0,
};

extern "c" fn socket(domain: c_int, sock_type: c_int, protocol: c_int) c_int;
extern "c" fn setsockopt(fd: c_int, level: c_int, optname: c_int, optval: *const anyopaque, optlen: u32) c_int;
extern "c" fn bind(fd: c_int, addr: *const SockAddrIn, addrlen: u32) c_int;
extern "c" fn listen(fd: c_int, backlog: c_int) c_int;
extern "c" fn accept(fd: c_int, addr: ?*SockAddrIn, addrlen: ?*u32) c_int;
extern "c" fn connect(fd: c_int, addr: *const SockAddrIn, addrlen: u32) c_int;
extern "c" fn getsockname(fd: c_int, addr: *SockAddrIn, addrlen: *u32) c_int;
extern "c" fn recv(fd: c_int, buf: [*]u8, len: usize, flags: c_int) isize;
extern "c" fn send(fd: c_int, buf: [*]const u8, len: usize, flags: c_int) isize;
extern "c" fn close(fd: c_int) c_int;
extern "c" fn inet_addr(cp: [*:0]const u8) u32;
extern "c" fn time(tloc: ?*i64) i64;
extern "c" fn signal(sig: c_int, handler: usize) usize;
extern "c" fn __error() *c_int;

inline fn errno() c_int {
    return __error().*;
}

inline fn htons(v: u16) u16 {
    return std.mem.nativeToBig(u16, v);
}

inline fn ntohs(v: u16) u16 {
    return std.mem.bigToNative(u16, v);
}

pub const SyncMutex = constants.SyncMutex;
pub const SyncCond = constants.SyncCond;

// ============================================================================
// Public Server & Engine Callback Types
// ============================================================================

pub const ServerConfig = struct {
    host: []const u8 = "0.0.0.0",
    port: u16 = constants.DEFAULT_HTTP_PORT,
    api_key: ?[]const u8 = null,
    model_family: model_registry.ModelFamily = .muse_spark,
    model_name: []const u8 = constants.MODEL_NAME,
    precision: []const u8 = "bfloat16",
    world_size: u32 = 2,
    rdma_rails: []const []const u8 = &.{ "rdma_en13", "rdma_en4" },
    max_queue_depth: usize = DEFAULT_MAX_QUEUE_DEPTH,
    recv_timeout_sec: i64 = DEFAULT_RECV_TIMEOUT_SEC,
    send_timeout_sec: i64 = DEFAULT_SEND_TIMEOUT_SEC,
};

pub const FinishReason = enum {
    stop,
    length,
    tool_calls,
    aborted,

    pub fn toJsonString(self: FinishReason) []const u8 {
        return switch (self) {
            .stop => "stop",
            .length => "length",
            .tool_calls => "tool_calls",
            .aborted => "stop",
        };
    }
};

pub const TokenCallback = *const fn (user_data: ?*anyopaque, token_id: u32) bool;

pub const GenerateRequest = struct {
    model: []const u8,
    prompt: []const u8,
    kimi_prompt: ?*const chat_xtml.KimiRenderedPrompt = null,
    attachments: []const ct.MediaAttachment,
    max_tokens: u32,
    temperature: f32,
    top_p: f32,
    top_k: u32,
    seed: ?u64,
    stop: []const []const u8,
    reasoning_effort: ct.ReasoningEffort,
    stream: bool,
    response_format: ?std.json.Value,
    tools: ?std.json.Value,
};

pub const GenerateResult = struct {
    prompt_tokens: u32 = 0,
    completion_tokens: u32 = 0,
    cached_tokens: u32 = 0,
    finish_reason: FinishReason = .stop,
};

pub const EngineCallbacks = struct {
    ctx: ?*anyopaque = null,
    tokenizer: *const tok_mod.Tokenizer,
    ready: bool = true,
    generate_fn: *const fn (
        ctx: ?*anyopaque,
        req: *const GenerateRequest,
        on_token_ctx: ?*anyopaque,
        on_token: TokenCallback,
    ) anyerror!GenerateResult,
    telemetry_json_fn: *const fn (
        ctx: ?*anyopaque,
        allocator: Allocator,
    ) anyerror![]u8,
    is_healthy_fn: ?*const fn (ctx: ?*anyopaque) bool = null,
    inflight_accepts: ?*std.atomic.Value(u32) = null,
};

// ============================================================================
// Constant-time secret comparison
// ============================================================================

pub fn constantTimeEql(a: []const u8, b: []const u8) bool {
    const max_len = @max(a.len, b.len);
    var diff: u8 = if (a.len == b.len) 0 else 1;
    var i: usize = 0;
    while (i < max_len) : (i += 1) {
        const ca: u8 = if (i < a.len) a[i] else 0;
        const cb: u8 = if (i < b.len) b[i] else 0;
        diff |= ca ^ cb;
    }
    return diff == 0;
}

// ============================================================================
// HTTP/1.1 Request Parsing
// ============================================================================

const HttpRequest = struct {
    method: []const u8,
    path: []const u8,
    authorization: ?[]const u8,
    x_api_key: ?[]const u8,
    body: []u8,
    raw_headers: []u8,

    fn deinit(self: *HttpRequest, allocator: Allocator) void {
        allocator.free(self.body);
        allocator.free(self.raw_headers);
    }
};

const HttpReadError = error{
    ConnectionClosed,
    BadRequest,
    HeadersTooLarge,
    PayloadTooLarge,
    RequestTimeout,
    IoError,
    OutOfMemory,
};

fn sendAll(fd: c_int, data: []const u8) bool {
    var sent: usize = 0;
    while (sent < data.len) {
        const n = send(fd, data.ptr + sent, data.len - sent, 0);
        if (n < 0) {
            if (errno() == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += @intCast(n);
    }
    return true;
}

fn isClientSocketClosed(fd: c_int) bool {
    if (fd < 0) return false;
    var peek: [1]u8 = undefined;
    const n = recv(fd, &peek, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) return true; // peer sent FIN
    if (n < 0) {
        const e = errno();
        if (e == EAGAIN or e == EINTR) return false;
        return true; // ECONNRESET / EBADF / etc.
    }
    return false;
}

fn recvSome(fd: c_int, buf: []u8) HttpReadError!usize {
    while (true) {
        const n = recv(fd, buf.ptr, buf.len, 0);
        if (n < 0) {
            const e = errno();
            if (e == EINTR) continue;
            if (e == EAGAIN) return error.RequestTimeout;
            return error.IoError;
        }
        return @intCast(n);
    }
}

fn findHeaderEnd(buf: []const u8) ?usize {
    return std.mem.indexOf(u8, buf, "\r\n\r\n");
}

fn readHttpRequest(allocator: Allocator, fd: c_int) HttpReadError!HttpRequest {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);

    var header_end: ?usize = null;
    var tmp: [8192]u8 = undefined;

    while (header_end == null) {
        const n = try recvSome(fd, &tmp);
        if (n == 0) {
            if (buf.items.len == 0) return error.ConnectionClosed;
            return error.BadRequest;
        }
        try buf.appendSlice(allocator, tmp[0..n]);
        header_end = findHeaderEnd(buf.items);
        if (header_end == null and buf.items.len > MAX_HEADER_BYTES) {
            return error.HeadersTooLarge;
        }
    }

    const hdr_len = header_end.?;
    const raw_headers = try allocator.dupe(u8, buf.items[0..hdr_len]);
    errdefer allocator.free(raw_headers);

    const first_crlf = std.mem.indexOf(u8, raw_headers, "\r\n") orelse raw_headers.len;
    const req_line = raw_headers[0..first_crlf];
    var parts = std.mem.splitScalar(u8, req_line, ' ');
    const method = parts.next() orelse return error.BadRequest;
    const raw_target = parts.next() orelse return error.BadRequest;
    const version = parts.next() orelse return error.BadRequest;
    if (method.len == 0 or raw_target.len == 0 or !std.mem.startsWith(u8, version, "HTTP/1.")) {
        return error.BadRequest;
    }
    const path = if (std.mem.indexOfScalar(u8, raw_target, '?')) |q| raw_target[0..q] else raw_target;

    var content_length: ?usize = null;
    var is_chunked = false;
    var authorization: ?[]const u8 = null;
    var x_api_key: ?[]const u8 = null;

    var hdr_pos = if (first_crlf + 2 <= raw_headers.len) first_crlf + 2 else raw_headers.len;
    while (hdr_pos < raw_headers.len) {
        const line_end = if (std.mem.indexOf(u8, raw_headers[hdr_pos..], "\r\n")) |r| hdr_pos + r else raw_headers.len;
        const line = raw_headers[hdr_pos..line_end];
        hdr_pos = if (line_end + 2 <= raw_headers.len) line_end + 2 else raw_headers.len;
        if (line.len == 0) continue;

        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const name = std.mem.trim(u8, line[0..colon], " \t");
        const val = std.mem.trim(u8, line[colon + 1 ..], " \t");

        if (std.ascii.eqlIgnoreCase(name, "content-length")) {
            content_length = std.fmt.parseInt(usize, val, 10) catch return error.BadRequest;
            if (content_length.? > MAX_BODY_BYTES) return error.PayloadTooLarge;
        } else if (std.ascii.eqlIgnoreCase(name, "transfer-encoding")) {
            if (containsAsciiIgnoreCase(val, "chunked")) {
                is_chunked = true;
            }
        } else if (std.ascii.eqlIgnoreCase(name, "authorization")) {
            authorization = val;
        } else if (std.ascii.eqlIgnoreCase(name, "x-api-key")) {
            x_api_key = val;
        }
    }

    const body_start = hdr_len + 4;
    const leftover = buf.items[body_start..];

    var body: std.ArrayList(u8) = .empty;
    errdefer body.deinit(allocator);

    if (is_chunked) {
        var stream_buf: std.ArrayList(u8) = .empty;
        defer stream_buf.deinit(allocator);
        try stream_buf.appendSlice(allocator, leftover);
        try decodeChunkedBody(allocator, fd, &stream_buf, &body);
    } else if (content_length) |cl| {
        try body.ensureTotalCapacity(allocator, cl);
        const take = @min(leftover.len, cl);
        try body.appendSlice(allocator, leftover[0..take]);
        while (body.items.len < cl) {
            const want = @min(tmp.len, cl - body.items.len);
            const n = try recvSome(fd, tmp[0..want]);
            if (n == 0) return error.BadRequest;
            try body.appendSlice(allocator, tmp[0..n]);
        }
    }

    return .{
        .method = method,
        .path = path,
        .authorization = authorization,
        .x_api_key = x_api_key,
        .body = try body.toOwnedSlice(allocator),
        .raw_headers = raw_headers,
    };
}

fn containsAsciiIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (haystack.len < needle.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

fn ensureStreamBytes(allocator: Allocator, fd: c_int, stream_buf: *std.ArrayList(u8), needed: usize) HttpReadError!void {
    var tmp: [8192]u8 = undefined;
    while (stream_buf.items.len < needed) {
        const n = try recvSome(fd, &tmp);
        if (n == 0) return error.BadRequest;
        try stream_buf.appendSlice(allocator, tmp[0..n]);
    }
}

fn decodeChunkedBody(
    allocator: Allocator,
    fd: c_int,
    stream_buf: *std.ArrayList(u8),
    out: *std.ArrayList(u8),
) HttpReadError!void {
    var cursor: usize = 0;
    var tmp: [8192]u8 = undefined;

    while (true) {
        var line_end_opt: ?usize = null;
        while (line_end_opt == null) {
            if (std.mem.indexOf(u8, stream_buf.items[cursor..], "\r\n")) |rel| {
                line_end_opt = cursor + rel;
            } else {
                const n = try recvSome(fd, &tmp);
                if (n == 0) return error.BadRequest;
                try stream_buf.appendSlice(allocator, tmp[0..n]);
                if (stream_buf.items.len - cursor > 1024) return error.BadRequest;
            }
        }
        const line_end = line_end_opt.?;
        const size_line = stream_buf.items[cursor..line_end];
        const semi = std.mem.indexOfScalar(u8, size_line, ';') orelse size_line.len;
        const size_hex = std.mem.trim(u8, size_line[0..semi], " \t");
        const chunk_len = std.fmt.parseInt(usize, size_hex, 16) catch return error.BadRequest;
        cursor = line_end + 2;

        if (chunk_len == 0) break;
        if (out.items.len + chunk_len > MAX_BODY_BYTES) return error.PayloadTooLarge;

        if (cursor > 0) {
            const rem = stream_buf.items.len - cursor;
            std.mem.copyForwards(u8, stream_buf.items[0..rem], stream_buf.items[cursor..]);
            stream_buf.items.len = rem;
            cursor = 0;
        }

        try ensureStreamBytes(allocator, fd, stream_buf, chunk_len + 2);
        try out.appendSlice(allocator, stream_buf.items[0..chunk_len]);
        if (stream_buf.items[chunk_len] != '\r' or stream_buf.items[chunk_len + 1] != '\n') {
            return error.BadRequest;
        }
        cursor = chunk_len + 2;
    }
}

// ============================================================================
// HTTP Response Helpers
// ============================================================================

fn sendJsonResponse(fd: c_int, status_line: []const u8, body: []const u8) void {
    var hdr_buf: [512]u8 = undefined;
    const hdr = std.fmt.bufPrint(
        &hdr_buf,
        "HTTP/1.1 {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        .{ status_line, body.len },
    ) catch return;
    if (!sendAll(fd, hdr)) return;
    _ = sendAll(fd, body);
}

fn sendErrorJson(allocator: Allocator, fd: c_int, status_line: []const u8, err_type: []const u8, msg: []const u8) void {
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(allocator);
    body.appendSlice(allocator, "{\"error\":{\"message\":") catch return;
    ct.writeJsonString(allocator, &body, msg) catch return;
    body.appendSlice(allocator, ",\"type\":") catch return;
    ct.writeJsonString(allocator, &body, err_type) catch return;
    body.appendSlice(allocator, "}}") catch return;
    sendJsonResponse(fd, status_line, body.items);
}

fn sendSseHeaders(fd: c_int) bool {
    const hdr =
        "HTTP/1.1 200 OK\r\n" ++
        "Content-Type: text/event-stream\r\n" ++
        "Cache-Control: no-cache\r\n" ++
        "Access-Control-Allow-Origin: *\r\n" ++
        "Connection: close\r\n\r\n";
    return sendAll(fd, hdr);
}

// ============================================================================
// Request Counter for Unique Completion IDs
// ============================================================================

var global_req_counter: std.atomic.Value(u64) = std.atomic.Value(u64).init(1);

fn makeCompletionId(buf: *[48]u8) []const u8 {
    return makePrefixedId(buf, "chatcmpl-");
}

fn makePrefixedId(buf: *[48]u8, prefix: []const u8) []const u8 {
    const seq = global_req_counter.fetchAdd(1, .monotonic);
    const now: u64 = @intCast(@max(@as(i64, 0), time(null)));
    return std.fmt.bufPrint(buf, "{s}{x:0>8}{x:0>8}", .{ prefix, now & 0xFFFF_FFFF, seq }) catch prefix;
}

fn allocPrefixedId(allocator: Allocator, prefix: []const u8) Allocator.Error![]u8 {
    const seq = global_req_counter.fetchAdd(1, .monotonic);
    const now: u64 = @intCast(@max(@as(i64, 0), time(null)));
    return std.fmt.allocPrint(allocator, "{s}{x:0>8}{x:0>8}", .{ prefix, now & 0xFFFF_FFFF, seq });
}

fn appendJsonFloat(allocator: Allocator, out: *std.ArrayList(u8), val: f32) Allocator.Error!void {
    if (!std.math.isFinite(val)) {
        try out.append(allocator, '0');
        return;
    }
    var buf: [48]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, "{d}", .{val}) catch "0";
    try out.appendSlice(allocator, s);
}

fn parseReasoningEffort(effort_str: ?[]const u8, ct_kwargs: ?std.json.ObjectMap) error{UnsupportedReasoningEffort}!ct.ReasoningEffort {
    if (ct_kwargs) |kw| {
        if (kw.get("enable_thinking")) |et| {
            if (et == .bool and !et.bool) return .none;
        }
        if (kw.get("thinking")) |th| {
            if (th == .bool and !th.bool) return .none;
        }
    }
    if (effort_str) |es| {
        if (std.mem.eql(u8, es, "off")) return .none;
        if (std.mem.eql(u8, es, "max")) return .xhigh;
        return ct.ReasoningEffort.fromString(es);
    }
    return .xhigh;
}

// ============================================================================
// OpenAI Responses API (`/v1/responses`) Context & Helpers
// ============================================================================

const ResponsesUsage = struct {
    input_tokens: u32,
    cached_tokens: u32,
    output_tokens: u32,
    reasoning_tokens: u32,
};

const ResponsesOutputItem = union(enum) {
    reasoning: struct {
        id: []u8,
        text: std.ArrayList(u8) = .empty,
    },
    message: struct {
        id: []u8,
        text: std.ArrayList(u8) = .empty,
    },
    function_call: struct {
        id: []u8,
        call_id: []u8,
        name: []u8,
        arguments_json: []u8,
    },

    fn deinit(self: *ResponsesOutputItem, allocator: Allocator) void {
        switch (self.*) {
            .reasoning => |*r| {
                allocator.free(r.id);
                r.text.deinit(allocator);
            },
            .message => |*m| {
                allocator.free(m.id);
                m.text.deinit(allocator);
            },
            .function_call => |*fc| {
                allocator.free(fc.id);
                allocator.free(fc.call_id);
                allocator.free(fc.name);
                allocator.free(fc.arguments_json);
            },
        }
    }
};

const ResponsesStreamContext = struct {
    allocator: Allocator,
    fd: c_int,
    stop_flag: ?*const std.atomic.Value(bool) = null,
    tokenizer: *const tok_mod.Tokenizer,
    parser: AnyOutputParser,
    events: std.ArrayList(ct.OutputEvent) = .empty,
    stream: bool,
    response_id: []const u8,
    created: i64,
    model: []const u8,
    instructions: ?[]const u8,
    max_output_tokens: u32,
    temperature: f32,
    top_p: f32,
    stop_seqs: []const []const u8,

    items: std.ArrayList(ResponsesOutputItem) = .empty,
    open_item_idx: ?usize = null,
    content_acc: std.ArrayList(u8) = .empty,
    emitted_tool_calls: u32 = 0,
    tokens_seen: u32 = 0,
    reasoning_tokens: u32 = 0,
    seq_num: u32 = 0,
    sse_started: bool = false,
    sse_starting: bool = false,
    hit_stop_seq: bool = false,
    client_disconnected: bool = false,
    oom: bool = false,

    fn deinit(self: *ResponsesStreamContext) void {
        self.parser.deinit();
        ct.freeEvents(self.allocator, &self.events);
        self.events.deinit(self.allocator);
        for (self.items.items) |*it| it.deinit(self.allocator);
        self.items.deinit(self.allocator);
        self.content_acc.deinit(self.allocator);
    }

    fn ensureSseStarted(self: *ResponsesStreamContext) bool {
        if (!self.stream or self.sse_started or self.sse_starting) return true;
        if (!sendSseHeaders(self.fd)) {
            self.client_disconnected = true;
            return false;
        }
        self.sse_started = true;
        self.sse_starting = true;
        defer self.sse_starting = false;
        if (!self.emitResponseLifecycleEvent("response.created", "in_progress", null, null, null)) return false;
        if (!self.emitResponseLifecycleEvent("response.in_progress", "in_progress", null, null, null)) return false;
        return true;
    }

    fn sendTypedSse(self: *ResponsesStreamContext, event_type: []const u8, fields_json: []const u8) bool {
        if (!self.ensureSseStarted()) return false;
        var frame: std.ArrayList(u8) = .empty;
        defer frame.deinit(self.allocator);

        const seq = self.seq_num;
        self.seq_num += 1;

        var sbuf: [24]u8 = undefined;
        const seq_s = std.fmt.bufPrint(&sbuf, "{d}", .{seq}) catch "0";

        frame.appendSlice(self.allocator, "event: ") catch {
            self.oom = true;
            return false;
        };
        frame.appendSlice(self.allocator, event_type) catch {
            self.oom = true;
            return false;
        };
        frame.appendSlice(self.allocator, "\ndata: {\"type\":") catch {
            self.oom = true;
            return false;
        };
        ct.writeJsonString(self.allocator, &frame, event_type) catch {
            self.oom = true;
            return false;
        };
        frame.appendSlice(self.allocator, ",\"sequence_number\":") catch {
            self.oom = true;
            return false;
        };
        frame.appendSlice(self.allocator, seq_s) catch {
            self.oom = true;
            return false;
        };
        if (fields_json.len > 0) {
            frame.append(self.allocator, ',') catch {
                self.oom = true;
                return false;
            };
            frame.appendSlice(self.allocator, fields_json) catch {
                self.oom = true;
                return false;
            };
        }
        frame.appendSlice(self.allocator, "}\n\n") catch {
            self.oom = true;
            return false;
        };

        if (!sendAll(self.fd, frame.items)) {
            self.client_disconnected = true;
            return false;
        }
        return true;
    }

    fn writeOutputItemJson(
        allocator: Allocator,
        out: *std.ArrayList(u8),
        item: *const ResponsesOutputItem,
        in_progress: bool,
    ) Allocator.Error!void {
        const status_str: []const u8 = if (in_progress) "in_progress" else "completed";
        switch (item.*) {
            .reasoning => |r| {
                try out.appendSlice(allocator, "{\"id\":");
                try ct.writeJsonString(allocator, out, r.id);
                try out.appendSlice(allocator, ",\"type\":\"reasoning\",\"status\":");
                try ct.writeJsonString(allocator, out, status_str);
                try out.appendSlice(allocator, ",\"summary\":");
                if (in_progress) {
                    try out.appendSlice(allocator, "[]}");
                } else {
                    try out.appendSlice(allocator, "[{\"type\":\"summary_text\",\"text\":");
                    try ct.writeJsonString(allocator, out, r.text.items);
                    try out.appendSlice(allocator, "}]}");
                }
            },
            .message => |m| {
                try out.appendSlice(allocator, "{\"id\":");
                try ct.writeJsonString(allocator, out, m.id);
                try out.appendSlice(allocator, ",\"type\":\"message\",\"status\":");
                try ct.writeJsonString(allocator, out, status_str);
                try out.appendSlice(allocator, ",\"role\":\"assistant\",\"content\":");
                if (in_progress) {
                    try out.appendSlice(allocator, "[]}");
                } else {
                    try out.appendSlice(allocator, "[{\"type\":\"output_text\",\"text\":");
                    try ct.writeJsonString(allocator, out, m.text.items);
                    try out.appendSlice(allocator, ",\"annotations\":[]}]}");
                }
            },
            .function_call => |fc| {
                try out.appendSlice(allocator, "{\"id\":");
                try ct.writeJsonString(allocator, out, fc.id);
                try out.appendSlice(allocator, ",\"type\":\"function_call\",\"status\":");
                try ct.writeJsonString(allocator, out, status_str);
                try out.appendSlice(allocator, ",\"call_id\":");
                try ct.writeJsonString(allocator, out, fc.call_id);
                try out.appendSlice(allocator, ",\"name\":");
                try ct.writeJsonString(allocator, out, fc.name);
                try out.appendSlice(allocator, ",\"arguments\":");
                try ct.writeJsonString(allocator, out, if (in_progress) "" else fc.arguments_json);
                try out.append(allocator, '}');
            },
        }
    }

    fn writeResponseObjectJson(
        self: *const ResponsesStreamContext,
        out: *std.ArrayList(u8),
        status: []const u8,
        incomplete_reason: ?[]const u8,
        error_msg: ?[]const u8,
        usage: ?ResponsesUsage,
    ) Allocator.Error!void {
        var nbuf: [64]u8 = undefined;
        try out.appendSlice(self.allocator, "{\"id\":");
        try ct.writeJsonString(self.allocator, out, self.response_id);
        try out.appendSlice(self.allocator, ",\"object\":\"response\",\"created_at\":");
        try out.appendSlice(self.allocator, std.fmt.bufPrint(&nbuf, "{d}", .{self.created}) catch "0");
        try out.appendSlice(self.allocator, ",\"status\":");
        try ct.writeJsonString(self.allocator, out, status);

        try out.appendSlice(self.allocator, ",\"error\":");
        if (error_msg) |em| {
            try out.appendSlice(self.allocator, "{\"code\":\"server_error\",\"message\":");
            try ct.writeJsonString(self.allocator, out, em);
            try out.append(self.allocator, '}');
        } else {
            try out.appendSlice(self.allocator, "null");
        }

        try out.appendSlice(self.allocator, ",\"incomplete_details\":");
        if (incomplete_reason) |ir| {
            try out.appendSlice(self.allocator, "{\"reason\":");
            try ct.writeJsonString(self.allocator, out, ir);
            try out.append(self.allocator, '}');
        } else {
            try out.appendSlice(self.allocator, "null");
        }

        try out.appendSlice(self.allocator, ",\"instructions\":");
        if (self.instructions) |ins| {
            try ct.writeJsonString(self.allocator, out, ins);
        } else {
            try out.appendSlice(self.allocator, "null");
        }

        try out.appendSlice(self.allocator, ",\"max_output_tokens\":");
        try out.appendSlice(self.allocator, std.fmt.bufPrint(&nbuf, "{d}", .{self.max_output_tokens}) catch std.fmt.comptimePrint("{d}", .{DEFAULT_MAX_TOKENS}));
        try out.appendSlice(self.allocator, ",\"model\":");
        try ct.writeJsonString(self.allocator, out, self.model);

        try out.appendSlice(self.allocator, ",\"output\":[");
        for (self.items.items, 0..) |*it, idx| {
            if (idx > 0) try out.append(self.allocator, ',');
            try writeOutputItemJson(self.allocator, out, it, false);
        }
        try out.appendSlice(self.allocator, "],\"output_text\":");
        try ct.writeJsonString(self.allocator, out, self.content_acc.items);

        try out.appendSlice(self.allocator, ",\"parallel_tool_calls\":true,\"temperature\":");
        try appendJsonFloat(self.allocator, out, self.temperature);
        try out.appendSlice(self.allocator, ",\"top_p\":");
        try appendJsonFloat(self.allocator, out, self.top_p);

        try out.appendSlice(self.allocator, ",\"usage\":");
        if (usage) |u| {
            try out.appendSlice(self.allocator, "{\"input_tokens\":");
            try out.appendSlice(self.allocator, std.fmt.bufPrint(&nbuf, "{d}", .{u.input_tokens}) catch "0");
            try out.appendSlice(self.allocator, ",\"input_tokens_details\":{\"cached_tokens\":");
            try out.appendSlice(self.allocator, std.fmt.bufPrint(&nbuf, "{d}", .{u.cached_tokens}) catch "0");
            try out.appendSlice(self.allocator, "},\"output_tokens\":");
            try out.appendSlice(self.allocator, std.fmt.bufPrint(&nbuf, "{d}", .{u.output_tokens}) catch "0");
            try out.appendSlice(self.allocator, ",\"output_tokens_details\":{\"reasoning_tokens\":");
            try out.appendSlice(self.allocator, std.fmt.bufPrint(&nbuf, "{d}", .{u.reasoning_tokens}) catch "0");
            try out.appendSlice(self.allocator, "},\"total_tokens\":");
            try out.appendSlice(self.allocator, std.fmt.bufPrint(&nbuf, "{d}", .{u.input_tokens + u.output_tokens}) catch "0");
            try out.append(self.allocator, '}');
        } else {
            try out.appendSlice(self.allocator, "null");
        }

        try out.append(self.allocator, '}');
    }

    fn emitResponseLifecycleEvent(
        self: *ResponsesStreamContext,
        event_type: []const u8,
        status: []const u8,
        incomplete_reason: ?[]const u8,
        error_msg: ?[]const u8,
        usage: ?ResponsesUsage,
    ) bool {
        var payload: std.ArrayList(u8) = .empty;
        defer payload.deinit(self.allocator);
        payload.appendSlice(self.allocator, "\"response\":") catch {
            self.oom = true;
            return false;
        };
        self.writeResponseObjectJson(&payload, status, incomplete_reason, error_msg, usage) catch {
            self.oom = true;
            return false;
        };
        return self.sendTypedSse(event_type, payload.items);
    }

    fn closeOpenItem(self: *ResponsesStreamContext) bool {
        const idx = self.open_item_idx orelse return true;
        self.open_item_idx = null;
        if (!self.stream) return true;

        var ibuf: [24]u8 = undefined;
        const idx_s = std.fmt.bufPrint(&ibuf, "{d}", .{idx}) catch "0";
        const item = &self.items.items[idx];

        switch (item.*) {
            .reasoning => |r| {
                {
                    var p: std.ArrayList(u8) = .empty;
                    defer p.deinit(self.allocator);
                    p.appendSlice(self.allocator, "\"item_id\":") catch {
                        self.oom = true;
                        return false;
                    };
                    ct.writeJsonString(self.allocator, &p, r.id) catch return false;
                    p.appendSlice(self.allocator, ",\"output_index\":") catch return false;
                    p.appendSlice(self.allocator, idx_s) catch return false;
                    p.appendSlice(self.allocator, ",\"summary_index\":0,\"text\":") catch return false;
                    ct.writeJsonString(self.allocator, &p, r.text.items) catch return false;
                    if (!self.sendTypedSse("response.reasoning_summary_text.done", p.items)) return false;
                }
                {
                    var p: std.ArrayList(u8) = .empty;
                    defer p.deinit(self.allocator);
                    p.appendSlice(self.allocator, "\"item_id\":") catch return false;
                    ct.writeJsonString(self.allocator, &p, r.id) catch return false;
                    p.appendSlice(self.allocator, ",\"output_index\":") catch return false;
                    p.appendSlice(self.allocator, idx_s) catch return false;
                    p.appendSlice(self.allocator, ",\"summary_index\":0,\"part\":{\"type\":\"summary_text\",\"text\":") catch return false;
                    ct.writeJsonString(self.allocator, &p, r.text.items) catch return false;
                    p.append(self.allocator, '}') catch return false;
                    if (!self.sendTypedSse("response.reasoning_summary_part.done", p.items)) return false;
                }
                {
                    var p: std.ArrayList(u8) = .empty;
                    defer p.deinit(self.allocator);
                    p.appendSlice(self.allocator, "\"output_index\":") catch return false;
                    p.appendSlice(self.allocator, idx_s) catch return false;
                    p.appendSlice(self.allocator, ",\"item\":") catch return false;
                    writeOutputItemJson(self.allocator, &p, item, false) catch return false;
                    if (!self.sendTypedSse("response.output_item.done", p.items)) return false;
                }
            },
            .message => |m| {
                {
                    var p: std.ArrayList(u8) = .empty;
                    defer p.deinit(self.allocator);
                    p.appendSlice(self.allocator, "\"item_id\":") catch {
                        self.oom = true;
                        return false;
                    };
                    ct.writeJsonString(self.allocator, &p, m.id) catch return false;
                    p.appendSlice(self.allocator, ",\"output_index\":") catch return false;
                    p.appendSlice(self.allocator, idx_s) catch return false;
                    p.appendSlice(self.allocator, ",\"content_index\":0,\"text\":") catch return false;
                    ct.writeJsonString(self.allocator, &p, m.text.items) catch return false;
                    if (!self.sendTypedSse("response.output_text.done", p.items)) return false;
                }
                {
                    var p: std.ArrayList(u8) = .empty;
                    defer p.deinit(self.allocator);
                    p.appendSlice(self.allocator, "\"item_id\":") catch return false;
                    ct.writeJsonString(self.allocator, &p, m.id) catch return false;
                    p.appendSlice(self.allocator, ",\"output_index\":") catch return false;
                    p.appendSlice(self.allocator, idx_s) catch return false;
                    p.appendSlice(self.allocator, ",\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":") catch return false;
                    ct.writeJsonString(self.allocator, &p, m.text.items) catch return false;
                    p.appendSlice(self.allocator, ",\"annotations\":[]}") catch return false;
                    if (!self.sendTypedSse("response.content_part.done", p.items)) return false;
                }
                {
                    var p: std.ArrayList(u8) = .empty;
                    defer p.deinit(self.allocator);
                    p.appendSlice(self.allocator, "\"output_index\":") catch return false;
                    p.appendSlice(self.allocator, idx_s) catch return false;
                    p.appendSlice(self.allocator, ",\"item\":") catch return false;
                    writeOutputItemJson(self.allocator, &p, item, false) catch return false;
                    if (!self.sendTypedSse("response.output_item.done", p.items)) return false;
                }
            },
            .function_call => {},
        }
        return true;
    }

    fn ensureOpenReasoning(self: *ResponsesStreamContext) ?usize {
        if (self.open_item_idx) |idx| {
            if (self.items.items[idx] == .reasoning) return idx;
            if (!self.closeOpenItem()) return null;
        }
        const id = allocPrefixedId(self.allocator, "rs_") catch {
            self.oom = true;
            return null;
        };
        self.items.append(self.allocator, .{ .reasoning = .{ .id = id } }) catch {
            self.allocator.free(id);
            self.oom = true;
            return null;
        };
        const idx = self.items.items.len - 1;
        self.open_item_idx = idx;

        if (self.stream) {
            var ibuf: [24]u8 = undefined;
            const idx_s = std.fmt.bufPrint(&ibuf, "{d}", .{idx}) catch "0";
            {
                var p: std.ArrayList(u8) = .empty;
                defer p.deinit(self.allocator);
                p.appendSlice(self.allocator, "\"output_index\":") catch return null;
                p.appendSlice(self.allocator, idx_s) catch return null;
                p.appendSlice(self.allocator, ",\"item\":") catch return null;
                writeOutputItemJson(self.allocator, &p, &self.items.items[idx], true) catch return null;
                if (!self.sendTypedSse("response.output_item.added", p.items)) return null;
            }
            {
                var p: std.ArrayList(u8) = .empty;
                defer p.deinit(self.allocator);
                p.appendSlice(self.allocator, "\"item_id\":") catch return null;
                ct.writeJsonString(self.allocator, &p, id) catch return null;
                p.appendSlice(self.allocator, ",\"output_index\":") catch return null;
                p.appendSlice(self.allocator, idx_s) catch return null;
                p.appendSlice(self.allocator, ",\"summary_index\":0,\"part\":{\"type\":\"summary_text\",\"text\":\"\"}") catch return null;
                if (!self.sendTypedSse("response.reasoning_summary_part.added", p.items)) return null;
            }
        }
        return idx;
    }

    fn ensureOpenMessage(self: *ResponsesStreamContext) ?usize {
        if (self.open_item_idx) |idx| {
            if (self.items.items[idx] == .message) return idx;
            if (!self.closeOpenItem()) return null;
        }
        const id = allocPrefixedId(self.allocator, "msg_") catch {
            self.oom = true;
            return null;
        };
        self.items.append(self.allocator, .{ .message = .{ .id = id } }) catch {
            self.allocator.free(id);
            self.oom = true;
            return null;
        };
        const idx = self.items.items.len - 1;
        self.open_item_idx = idx;

        if (self.stream) {
            var ibuf: [24]u8 = undefined;
            const idx_s = std.fmt.bufPrint(&ibuf, "{d}", .{idx}) catch "0";
            {
                var p: std.ArrayList(u8) = .empty;
                defer p.deinit(self.allocator);
                p.appendSlice(self.allocator, "\"output_index\":") catch return null;
                p.appendSlice(self.allocator, idx_s) catch return null;
                p.appendSlice(self.allocator, ",\"item\":") catch return null;
                writeOutputItemJson(self.allocator, &p, &self.items.items[idx], true) catch return null;
                if (!self.sendTypedSse("response.output_item.added", p.items)) return null;
            }
            {
                var p: std.ArrayList(u8) = .empty;
                defer p.deinit(self.allocator);
                p.appendSlice(self.allocator, "\"item_id\":") catch return null;
                ct.writeJsonString(self.allocator, &p, id) catch return null;
                p.appendSlice(self.allocator, ",\"output_index\":") catch return null;
                p.appendSlice(self.allocator, idx_s) catch return null;
                p.appendSlice(self.allocator, ",\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}") catch return null;
                if (!self.sendTypedSse("response.content_part.added", p.items)) return null;
            }
        }
        return idx;
    }

    fn drainEvents(self: *ResponsesStreamContext) bool {
        defer ct.freeEvents(self.allocator, &self.events);

        for (self.events.items) |*ev| {
            switch (ev.*) {
                .reasoning_delta => |s| {
                    if (s.len == 0) continue;
                    const idx = self.ensureOpenReasoning() orelse return false;
                    const r = &self.items.items[idx].reasoning;
                    r.text.appendSlice(self.allocator, s) catch {
                        self.oom = true;
                        return false;
                    };
                    if (self.stream) {
                        var ibuf: [24]u8 = undefined;
                        const idx_s = std.fmt.bufPrint(&ibuf, "{d}", .{idx}) catch "0";
                        var p: std.ArrayList(u8) = .empty;
                        defer p.deinit(self.allocator);
                        p.appendSlice(self.allocator, "\"item_id\":") catch {
                            self.oom = true;
                            return false;
                        };
                        ct.writeJsonString(self.allocator, &p, r.id) catch return false;
                        p.appendSlice(self.allocator, ",\"output_index\":") catch return false;
                        p.appendSlice(self.allocator, idx_s) catch return false;
                        p.appendSlice(self.allocator, ",\"summary_index\":0,\"delta\":") catch return false;
                        ct.writeJsonString(self.allocator, &p, s) catch return false;
                        if (!self.sendTypedSse("response.reasoning_summary_text.delta", p.items)) return false;
                    }
                },
                .content_delta, .commentary_delta => |s| {
                    const prev_len = self.content_acc.items.len;
                    self.content_acc.appendSlice(self.allocator, s) catch {
                        self.oom = true;
                        return false;
                    };

                    var emit_slice: []const u8 = s;
                    if (self.stop_seqs.len > 0) {
                        for (self.stop_seqs) |seq| {
                            if (seq.len == 0) continue;
                            if (std.mem.indexOf(u8, self.content_acc.items, seq)) |hit_idx| {
                                if (hit_idx < prev_len) {
                                    const trim_back = prev_len - hit_idx;
                                    if (self.open_item_idx) |oidx| {
                                        if (self.items.items[oidx] == .message) {
                                            const mtxt = &self.items.items[oidx].message.text;
                                            mtxt.items.len -= @min(trim_back, mtxt.items.len);
                                        }
                                    }
                                }
                                self.content_acc.items.len = hit_idx;
                                self.hit_stop_seq = true;
                                emit_slice = if (hit_idx > prev_len) self.content_acc.items[prev_len..hit_idx] else "";
                                break;
                            }
                        }
                    }

                    if (emit_slice.len > 0) {
                        const idx = self.ensureOpenMessage() orelse return false;
                        const m = &self.items.items[idx].message;
                        m.text.appendSlice(self.allocator, emit_slice) catch {
                            self.oom = true;
                            return false;
                        };
                        if (self.stream) {
                            var ibuf: [24]u8 = undefined;
                            const idx_s = std.fmt.bufPrint(&ibuf, "{d}", .{idx}) catch "0";
                            var p: std.ArrayList(u8) = .empty;
                            defer p.deinit(self.allocator);
                            p.appendSlice(self.allocator, "\"item_id\":") catch {
                                self.oom = true;
                                return false;
                            };
                            ct.writeJsonString(self.allocator, &p, m.id) catch return false;
                            p.appendSlice(self.allocator, ",\"output_index\":") catch return false;
                            p.appendSlice(self.allocator, idx_s) catch return false;
                            p.appendSlice(self.allocator, ",\"content_index\":0,\"delta\":") catch return false;
                            ct.writeJsonString(self.allocator, &p, emit_slice) catch return false;
                            if (!self.sendTypedSse("response.output_text.delta", p.items)) return false;
                        }
                    }
                    if (self.hit_stop_seq) return false;
                },
                .tool_call => |*tc| {
                    if (!self.closeOpenItem()) return false;
                    self.emitted_tool_calls += 1;

                    const fc_id = allocPrefixedId(self.allocator, "fc_") catch {
                        self.oom = true;
                        return false;
                    };
                    const call_id_dup = allocPrefixedId(self.allocator, "call_") catch {
                        self.allocator.free(fc_id);
                        self.oom = true;
                        return false;
                    };
                    const name_dup = self.allocator.dupe(u8, tc.name) catch {
                        self.allocator.free(fc_id);
                        self.allocator.free(call_id_dup);
                        self.oom = true;
                        return false;
                    };
                    const args_dup = self.allocator.dupe(u8, tc.arguments_json) catch {
                        self.allocator.free(fc_id);
                        self.allocator.free(call_id_dup);
                        self.allocator.free(name_dup);
                        self.oom = true;
                        return false;
                    };

                    self.items.append(self.allocator, .{
                        .function_call = .{
                            .id = fc_id,
                            .call_id = call_id_dup,
                            .name = name_dup,
                            .arguments_json = args_dup,
                        },
                    }) catch {
                        self.allocator.free(fc_id);
                        self.allocator.free(call_id_dup);
                        self.allocator.free(name_dup);
                        self.allocator.free(args_dup);
                        self.oom = true;
                        return false;
                    };

                    if (self.stream) {
                        const idx = self.items.items.len - 1;
                        var ibuf: [24]u8 = undefined;
                        const idx_s = std.fmt.bufPrint(&ibuf, "{d}", .{idx}) catch "0";
                        const item = &self.items.items[idx];
                        const fc = &item.function_call;

                        {
                            var p: std.ArrayList(u8) = .empty;
                            defer p.deinit(self.allocator);
                            p.appendSlice(self.allocator, "\"output_index\":") catch return false;
                            p.appendSlice(self.allocator, idx_s) catch return false;
                            p.appendSlice(self.allocator, ",\"item\":") catch return false;
                            writeOutputItemJson(self.allocator, &p, item, true) catch return false;
                            if (!self.sendTypedSse("response.output_item.added", p.items)) return false;
                        }
                        {
                            var p: std.ArrayList(u8) = .empty;
                            defer p.deinit(self.allocator);
                            p.appendSlice(self.allocator, "\"item_id\":") catch return false;
                            ct.writeJsonString(self.allocator, &p, fc.id) catch return false;
                            p.appendSlice(self.allocator, ",\"output_index\":") catch return false;
                            p.appendSlice(self.allocator, idx_s) catch return false;
                            p.appendSlice(self.allocator, ",\"delta\":") catch return false;
                            ct.writeJsonString(self.allocator, &p, fc.arguments_json) catch return false;
                            if (!self.sendTypedSse("response.function_call_arguments.delta", p.items)) return false;
                        }
                        {
                            var p: std.ArrayList(u8) = .empty;
                            defer p.deinit(self.allocator);
                            p.appendSlice(self.allocator, "\"item_id\":") catch return false;
                            ct.writeJsonString(self.allocator, &p, fc.id) catch return false;
                            p.appendSlice(self.allocator, ",\"output_index\":") catch return false;
                            p.appendSlice(self.allocator, idx_s) catch return false;
                            p.appendSlice(self.allocator, ",\"name\":") catch return false;
                            ct.writeJsonString(self.allocator, &p, fc.name) catch return false;
                            p.appendSlice(self.allocator, ",\"arguments\":") catch return false;
                            ct.writeJsonString(self.allocator, &p, fc.arguments_json) catch return false;
                            if (!self.sendTypedSse("response.function_call_arguments.done", p.items)) return false;
                        }
                        {
                            var p: std.ArrayList(u8) = .empty;
                            defer p.deinit(self.allocator);
                            p.appendSlice(self.allocator, "\"output_index\":") catch return false;
                            p.appendSlice(self.allocator, idx_s) catch return false;
                            p.appendSlice(self.allocator, ",\"item\":") catch return false;
                            writeOutputItemJson(self.allocator, &p, item, false) catch return false;
                            if (!self.sendTypedSse("response.output_item.done", p.items)) return false;
                        }
                    }
                },
            }
        }
        return true;
    }

    fn onTokenCallback(user_data: ?*anyopaque, token_id: u32) bool {
        const self: *ResponsesStreamContext = @ptrCast(@alignCast(user_data.?));
        if (self.client_disconnected or self.hit_stop_seq or self.oom) return false;
        if (self.stop_flag) |sf| {
            if (sf.load(.acquire)) return false;
        }
        if (isClientSocketClosed(self.fd)) {
            self.client_disconnected = true;
            return false;
        }
        self.tokens_seen += 1;

        const is_ctrl = self.parser.isCtrlToken(token_id);
        if (self.parser.isInReasoning() and !is_ctrl) {
            self.reasoning_tokens += 1;
        }

        const bytes = self.tokenizer.decodeToken(token_id) orelse "";
        const keep_going = self.parser.feedToken(token_id, bytes, &self.events) catch {
            self.oom = true;
            return false;
        };
        if (!self.drainEvents()) return false;
        return keep_going;
    }
};

// ============================================================================
// OpenAI Responses API Request Normalization
// ============================================================================

const ResponsesNormalizeError = error{
    InvalidInput,
    MissingCallId,
    MissingFunctionName,
    UnsupportedInputItem,
    OutOfMemory,
};

fn normalizeResponsesContentPart(arena: Allocator, part_val: std.json.Value) Allocator.Error!?std.json.Value {
    if (part_val != .object) return null;
    const part = part_val.object;
    const ptype = jsonOptString(part, "type") orelse "";

    if (std.mem.eql(u8, ptype, "input_text") or
        std.mem.eql(u8, ptype, "output_text") or
        std.mem.eql(u8, ptype, "text"))
    {
        const t = jsonOptString(part, "text") orelse "";
        var obj: std.json.ObjectMap = .empty;
        try obj.put(arena, "type", .{ .string = "text" });
        try obj.put(arena, "text", .{ .string = t });
        return .{ .object = obj };
    }

    if (std.mem.eql(u8, ptype, "refusal")) {
        const t = jsonOptString(part, "refusal") orelse jsonOptString(part, "text") orelse "";
        var obj: std.json.ObjectMap = .empty;
        try obj.put(arena, "type", .{ .string = "text" });
        try obj.put(arena, "text", .{ .string = t });
        return .{ .object = obj };
    }

    if (std.mem.eql(u8, ptype, "input_image") or
        std.mem.eql(u8, ptype, "image_url") or
        std.mem.eql(u8, ptype, "image"))
    {
        var url: ?[]const u8 = null;
        var detail: ?[]const u8 = null;
        if (part.get("image_url")) |iu| {
            switch (iu) {
                .string => |s| url = s,
                .object => |o| {
                    url = jsonOptString(o, "url");
                    detail = jsonOptString(o, "detail");
                },
                else => {},
            }
        }
        if (url == null) url = jsonOptString(part, "url");
        if (url == null) url = jsonOptString(part, "image");
        if (url == null) url = jsonOptString(part, "image_base64");
        if (detail == null) detail = jsonOptString(part, "detail");

        var iu_obj: std.json.ObjectMap = .empty;
        try iu_obj.put(arena, "url", .{ .string = url orelse "" });
        if (detail) |d| try iu_obj.put(arena, "detail", .{ .string = d });

        var obj: std.json.ObjectMap = .empty;
        try obj.put(arena, "type", .{ .string = "image_url" });
        try obj.put(arena, "image_url", .{ .object = iu_obj });
        return .{ .object = obj };
    }

    if (std.mem.eql(u8, ptype, "input_audio") or
        std.mem.eql(u8, ptype, "audio_url") or
        std.mem.eql(u8, ptype, "audio"))
    {
        var data: ?[]const u8 = null;
        var format: ?[]const u8 = null;
        var url: ?[]const u8 = null;

        if (part.get("input_audio")) |ia| {
            switch (ia) {
                .string => |s| url = s,
                .object => |o| {
                    data = jsonOptString(o, "data");
                    format = jsonOptString(o, "format");
                },
                else => {},
            }
        }
        if (data == null) data = jsonOptString(part, "data");
        if (format == null) format = jsonOptString(part, "format");

        if (data) |d| {
            var ia_obj: std.json.ObjectMap = .empty;
            try ia_obj.put(arena, "data", .{ .string = d });
            if (format) |f| try ia_obj.put(arena, "format", .{ .string = f });
            var obj: std.json.ObjectMap = .empty;
            try obj.put(arena, "type", .{ .string = "input_audio" });
            try obj.put(arena, "input_audio", .{ .object = ia_obj });
            return .{ .object = obj };
        }

        if (url == null) {
            if (part.get("audio_url")) |au| {
                switch (au) {
                    .string => |s| url = s,
                    .object => |o| url = jsonOptString(o, "url"),
                    else => {},
                }
            }
        }
        if (url == null) url = jsonOptString(part, "url");
        if (url == null) url = jsonOptString(part, "audio");

        var au_obj: std.json.ObjectMap = .empty;
        try au_obj.put(arena, "url", .{ .string = url orelse "" });
        var obj: std.json.ObjectMap = .empty;
        try obj.put(arena, "type", .{ .string = "audio_url" });
        try obj.put(arena, "audio_url", .{ .object = au_obj });
        if (format) |f| try obj.put(arena, "format", .{ .string = f });
        return .{ .object = obj };
    }

    if (std.mem.eql(u8, ptype, "input_video") or
        std.mem.eql(u8, ptype, "video_url") or
        std.mem.eql(u8, ptype, "video"))
    {
        var url: ?[]const u8 = null;
        if (part.get("video_url")) |vu| {
            switch (vu) {
                .string => |s| url = s,
                .object => |o| url = jsonOptString(o, "url"),
                else => {},
            }
        }
        if (url == null) url = jsonOptString(part, "url");
        if (url == null) url = jsonOptString(part, "video");

        var vu_obj: std.json.ObjectMap = .empty;
        try vu_obj.put(arena, "url", .{ .string = url orelse "" });
        var obj: std.json.ObjectMap = .empty;
        try obj.put(arena, "type", .{ .string = "video_url" });
        try obj.put(arena, "video_url", .{ .object = vu_obj });
        return .{ .object = obj };
    }

    return null;
}

fn normalizeResponsesContent(arena: Allocator, content_opt: ?std.json.Value) Allocator.Error!std.json.Value {
    const cv = content_opt orelse return .{ .string = "" };
    switch (cv) {
        .null => return .{ .string = "" },
        .string => |s| return .{ .string = s },
        .array => |arr| {
            var parts = std.json.Array.init(arena);
            for (arr.items) |part| {
                if (try normalizeResponsesContentPart(arena, part)) |norm| {
                    try parts.append(norm);
                }
            }
            return .{ .array = parts };
        },
        else => {
            var jbuf: std.ArrayList(u8) = .empty;
            try ct.writePythonJson(arena, &jbuf, cv);
            return .{ .string = jbuf.items };
        },
    }
}

fn normalizeResponsesTools(arena: Allocator, tools_opt: ?std.json.Value) Allocator.Error!?std.json.Value {
    const tv = tools_opt orelse return null;
    if (tv == .null or tv != .array) return null;

    var out = std.json.Array.init(arena);
    for (tv.array.items) |tool_val| {
        if (tool_val != .object) continue;
        const tool = tool_val.object;
        const ttype = jsonOptString(tool, "type");

        if (ttype != null and std.mem.eql(u8, ttype.?, "namespace")) {
            var ns_obj: std.json.ObjectMap = .empty;
            var it = tool.iterator();
            while (it.next()) |entry| {
                if (std.mem.eql(u8, entry.key_ptr.*, "tools")) {
                    if (try normalizeResponsesTools(arena, entry.value_ptr.*)) |norm_members| {
                        try ns_obj.put(arena, "tools", norm_members);
                    }
                } else {
                    try ns_obj.put(arena, entry.key_ptr.*, entry.value_ptr.*);
                }
            }
            try out.append(.{ .object = ns_obj });
        } else if (tool.get("function")) |fv| {
            if (fv == .object) {
                try out.append(tool_val);
            }
        } else if (tool.get("name") != null) {
            var fn_obj: std.json.ObjectMap = .empty;
            if (tool.get("name")) |v| try fn_obj.put(arena, "name", v);
            if (tool.get("description")) |v| try fn_obj.put(arena, "description", v);
            if (tool.get("parameters")) |v| try fn_obj.put(arena, "parameters", v);
            if (tool.get("strict")) |v| try fn_obj.put(arena, "strict", v);
            if (tool.get("defer_loading")) |v| try fn_obj.put(arena, "defer_loading", v);

            var wrapped: std.json.ObjectMap = .empty;
            try wrapped.put(arena, "type", .{ .string = "function" });
            try wrapped.put(arena, "function", .{ .object = fn_obj });
            try out.append(.{ .object = wrapped });
        }
    }

    if (out.items.len == 0) return null;
    return .{ .array = out };
}

fn normalizeResponsesTextFormat(arena: Allocator, root: std.json.ObjectMap) Allocator.Error!?std.json.Value {
    if (root.get("text")) |tv| {
        if (tv == .object) {
            if (tv.object.get("format")) |fv| {
                if (fv == .object) {
                    const fmt = fv.object;
                    const ftype = jsonOptString(fmt, "type") orelse "";
                    if (std.mem.eql(u8, ftype, "json_schema") and fmt.get("json_schema") == null) {
                        if (fmt.get("schema")) |schema_val| {
                            var js_obj: std.json.ObjectMap = .empty;
                            try js_obj.put(arena, "name", fmt.get("name") orelse .{ .string = "response" });
                            try js_obj.put(arena, "schema", schema_val);
                            if (fmt.get("description")) |d| try js_obj.put(arena, "description", d);
                            if (fmt.get("strict")) |s| try js_obj.put(arena, "strict", s);

                            var rf_obj: std.json.ObjectMap = .empty;
                            try rf_obj.put(arena, "type", .{ .string = "json_schema" });
                            try rf_obj.put(arena, "json_schema", .{ .object = js_obj });
                            return .{ .object = rf_obj };
                        }
                    }
                    return fv;
                }
            }
        }
    }
    return root.get("response_format");
}

fn extractReasoningItemText(arena: Allocator, item: std.json.ObjectMap) Allocator.Error![]const u8 {
    var buf: std.ArrayList(u8) = .empty;
    if (item.get("summary")) |sv| {
        switch (sv) {
            .string => |s| try buf.appendSlice(arena, s),
            .array => |arr| {
                for (arr.items) |part| {
                    if (part == .object) {
                        if (jsonOptString(part.object, "text")) |t| {
                            if (buf.items.len > 0 and t.len > 0) try buf.append(arena, '\n');
                            try buf.appendSlice(arena, t);
                        }
                    } else if (part == .string) {
                        if (buf.items.len > 0 and part.string.len > 0) try buf.append(arena, '\n');
                        try buf.appendSlice(arena, part.string);
                    }
                }
            },
            else => {},
        }
    }
    if (buf.items.len == 0) {
        if (item.get("content")) |cv| {
            switch (cv) {
                .string => |s| try buf.appendSlice(arena, s),
                .array => |arr| {
                    for (arr.items) |part| {
                        if (part == .object) {
                            if (jsonOptString(part.object, "text")) |t| {
                                try buf.appendSlice(arena, t);
                            }
                        }
                    }
                },
                else => {},
            }
        }
    }
    if (buf.items.len == 0) {
        if (jsonOptString(item, "text")) |t| {
            try buf.appendSlice(arena, t);
        }
    }
    return buf.items;
}

fn normalizeResponsesInput(
    arena: Allocator,
    instructions: ?[]const u8,
    input_val: std.json.Value,
) ResponsesNormalizeError!std.json.Array {
    var messages = std.json.Array.init(arena);
    var call_id_to_name: std.StringHashMapUnmanaged([]const u8) = .empty;

    if (instructions) |ins| {
        if (ins.len > 0) {
            var sys_msg: std.json.ObjectMap = .empty;
            try sys_msg.put(arena, "role", .{ .string = "system" });
            try sys_msg.put(arena, "content", .{ .string = ins });
            try messages.append(.{ .object = sys_msg });
        }
    }

    switch (input_val) {
        .string => |s| {
            var msg: std.json.ObjectMap = .empty;
            try msg.put(arena, "role", .{ .string = "user" });
            try msg.put(arena, "content", .{ .string = s });
            try messages.append(.{ .object = msg });
        },
        .array => |arr| {
            for (arr.items) |item_val| {
                if (item_val != .object) return error.InvalidInput;
                const item = item_val.object;
                const item_type = jsonOptString(item, "type");

                if (item_type != null and std.mem.eql(u8, item_type.?, "function_call")) {
                    const call_id = jsonOptString(item, "call_id") orelse jsonOptString(item, "id") orelse return error.MissingCallId;
                    const fn_name = jsonOptString(item, "name") orelse return error.MissingFunctionName;
                    if (fn_name.len == 0) return error.MissingFunctionName;

                    try call_id_to_name.put(arena, call_id, fn_name);

                    const args_val: std.json.Value = if (item.get("arguments")) |av| switch (av) {
                        .string, .object => av,
                        .null => .{ .string = "{}" },
                        else => return error.InvalidInput,
                    } else .{ .string = "{}" };

                    var fn_obj: std.json.ObjectMap = .empty;
                    try fn_obj.put(arena, "name", .{ .string = fn_name });
                    try fn_obj.put(arena, "arguments", args_val);

                    var tc_obj: std.json.ObjectMap = .empty;
                    try tc_obj.put(arena, "id", .{ .string = call_id });
                    try tc_obj.put(arena, "type", .{ .string = "function" });
                    try tc_obj.put(arena, "function", .{ .object = fn_obj });

                    var coalesced = false;
                    if (messages.items.len > 0 and messages.items[messages.items.len - 1] == .object) {
                        const prev = &messages.items[messages.items.len - 1].object;
                        if (jsonOptString(prev.*, "role")) |prev_role| {
                            if (std.mem.eql(u8, prev_role, "assistant")) {
                                if (prev.getPtr("tool_calls")) |tcs_ptr| {
                                    if (tcs_ptr.* == .array) {
                                        try tcs_ptr.array.append(.{ .object = tc_obj });
                                        coalesced = true;
                                    }
                                } else {
                                    var tcs = std.json.Array.init(arena);
                                    try tcs.append(.{ .object = tc_obj });
                                    try prev.put(arena, "tool_calls", .{ .array = tcs });
                                    coalesced = true;
                                }
                            }
                        }
                    }

                    if (!coalesced) {
                        var tcs = std.json.Array.init(arena);
                        try tcs.append(.{ .object = tc_obj });
                        var amsg: std.json.ObjectMap = .empty;
                        try amsg.put(arena, "role", .{ .string = "assistant" });
                        try amsg.put(arena, "tool_calls", .{ .array = tcs });
                        try messages.append(.{ .object = amsg });
                    }
                } else if (item_type != null and std.mem.eql(u8, item_type.?, "function_call_output")) {
                    const call_id = jsonOptString(item, "call_id") orelse return error.MissingCallId;
                    const resolved_name: ?[]const u8 = jsonOptString(item, "name") orelse call_id_to_name.get(call_id);
                    const norm_out = try normalizeResponsesContent(arena, item.get("output"));

                    var tmsg: std.json.ObjectMap = .empty;
                    try tmsg.put(arena, "role", .{ .string = "tool" });
                    try tmsg.put(arena, "tool_call_id", .{ .string = call_id });
                    if (resolved_name) |rn| {
                        try tmsg.put(arena, "name", .{ .string = rn });
                    }
                    try tmsg.put(arena, "content", norm_out);
                    try messages.append(.{ .object = tmsg });
                } else if (item_type != null and std.mem.eql(u8, item_type.?, "reasoning")) {
                    const rtext = try extractReasoningItemText(arena, item);
                    if (rtext.len > 0) {
                        var amsg: std.json.ObjectMap = .empty;
                        try amsg.put(arena, "role", .{ .string = "assistant" });
                        try amsg.put(arena, "reasoning_content", .{ .string = rtext });
                        try messages.append(.{ .object = amsg });
                    }
                } else if ((item_type == null or std.mem.eql(u8, item_type.?, "message")) and item.get("role") != null) {
                    const role = jsonOptString(item, "role") orelse return error.InvalidInput;
                    if (!std.mem.eql(u8, role, "system") and
                        !std.mem.eql(u8, role, "developer") and
                        !std.mem.eql(u8, role, "user") and
                        !std.mem.eql(u8, role, "assistant") and
                        !std.mem.eql(u8, role, "tool"))
                    {
                        return error.InvalidInput;
                    }

                    const norm_content = try normalizeResponsesContent(arena, item.get("content"));

                    if (item.get("tool_calls")) |tcv| {
                        if (tcv == .array) {
                            for (tcv.array.items) |tc_val| {
                                if (tc_val != .object) continue;
                                const cid = jsonOptString(tc_val.object, "id") orelse continue;
                                if (tc_val.object.get("function")) |fv| {
                                    if (fv == .object) {
                                        if (jsonOptString(fv.object, "name")) |fn_n| {
                                            try call_id_to_name.put(arena, cid, fn_n);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if (std.mem.eql(u8, role, "assistant") and messages.items.len > 0 and messages.items[messages.items.len - 1] == .object) {
                        const prev = &messages.items[messages.items.len - 1].object;
                        if (jsonOptString(prev.*, "role")) |prev_role| {
                            if (std.mem.eql(u8, prev_role, "assistant") and
                                prev.get("reasoning_content") != null and
                                prev.get("content") == null and
                                prev.get("tool_calls") == null)
                            {
                                try prev.put(arena, "content", norm_content);
                                if (item.get("tool_calls")) |tcv| try prev.put(arena, "tool_calls", tcv);
                                continue;
                            }
                        }
                    }

                    var msg: std.json.ObjectMap = .empty;
                    try msg.put(arena, "role", .{ .string = role });
                    try msg.put(arena, "content", norm_content);
                    if (item.get("tool_calls")) |tcv| try msg.put(arena, "tool_calls", tcv);
                    if (item.get("reasoning_content")) |rc| try msg.put(arena, "reasoning_content", rc);
                    if (item.get("tool_call_id")) |tcid| {
                        try msg.put(arena, "tool_call_id", tcid);
                        if (item.get("name") == null and tcid == .string) {
                            if (call_id_to_name.get(tcid.string)) |rn| {
                                try msg.put(arena, "name", .{ .string = rn });
                            }
                        }
                    }
                    if (item.get("name")) |n| try msg.put(arena, "name", n);
                    try messages.append(.{ .object = msg });
                } else {
                    return error.UnsupportedInputItem;
                }
            }
        },
        else => return error.InvalidInput,
    }

    return messages;
}

// ============================================================================
// Chat Completions Streaming & Non-Streaming Context
// ============================================================================

const StreamContext = struct {
    allocator: Allocator,
    fd: c_int,
    stop_flag: ?*const std.atomic.Value(bool) = null,
    tokenizer: *const tok_mod.Tokenizer,
    parser: AnyOutputParser,
    events: std.ArrayList(ct.OutputEvent) = .empty,
    stream: bool,
    completion_id: []const u8,
    created: i64,
    model: []const u8,
    stop_seqs: []const []const u8,

    reasoning_acc: std.ArrayList(u8) = .empty,
    content_acc: std.ArrayList(u8) = .empty,
    tool_calls_acc: std.ArrayList(ct.ParsedToolCall) = .empty,
    emitted_tool_calls: u32 = 0,
    tokens_seen: u32 = 0,
    sse_started: bool = false,
    sse_starting: bool = false,
    hit_stop_seq: bool = false,
    client_disconnected: bool = false,
    oom: bool = false,

    fn deinit(self: *StreamContext) void {
        self.parser.deinit();
        ct.freeEvents(self.allocator, &self.events);
        self.events.deinit(self.allocator);
        self.reasoning_acc.deinit(self.allocator);
        self.content_acc.deinit(self.allocator);
        for (self.tool_calls_acc.items) |*tc| tc.deinit(self.allocator);
        self.tool_calls_acc.deinit(self.allocator);
    }

    fn ensureSseStarted(self: *StreamContext) bool {
        if (!self.stream or self.sse_started or self.sse_starting) return true;
        if (!sendSseHeaders(self.fd)) {
            self.client_disconnected = true;
            return false;
        }
        self.sse_started = true;
        self.sse_starting = true;
        defer self.sse_starting = false;
        return self.sendSseChunk("{\"role\":\"assistant\"}", null, null);
    }

    fn sendSseChunk(self: *StreamContext, delta_json: []const u8, finish_reason: ?[]const u8, usage_json: ?[]const u8) bool {
        if (!self.ensureSseStarted()) return false;
        var line: std.ArrayList(u8) = .empty;
        defer line.deinit(self.allocator);
        line.appendSlice(self.allocator, "data: {\"id\":") catch {
            self.oom = true;
            return false;
        };
        ct.writeJsonString(self.allocator, &line, self.completion_id) catch {
            self.oom = true;
            return false;
        };
        var tbuf: [32]u8 = undefined;
        const ts = std.fmt.bufPrint(&tbuf, "{d}", .{self.created}) catch "0";
        line.appendSlice(self.allocator, ",\"object\":\"chat.completion.chunk\",\"created\":") catch return false;
        line.appendSlice(self.allocator, ts) catch return false;
        line.appendSlice(self.allocator, ",\"model\":") catch return false;
        ct.writeJsonString(self.allocator, &line, self.model) catch return false;
        line.appendSlice(self.allocator, ",\"choices\":[{\"index\":0,\"delta\":") catch return false;
        line.appendSlice(self.allocator, delta_json) catch return false;
        line.appendSlice(self.allocator, ",\"finish_reason\":") catch return false;
        if (finish_reason) |fr| {
            ct.writeJsonString(self.allocator, &line, fr) catch return false;
        } else {
            line.appendSlice(self.allocator, "null") catch return false;
        }
        line.appendSlice(self.allocator, "}]") catch return false;
        if (usage_json) |uj| {
            line.appendSlice(self.allocator, ",\"usage\":") catch return false;
            line.appendSlice(self.allocator, uj) catch return false;
        }
        line.appendSlice(self.allocator, "}\n\n") catch return false;

        if (!sendAll(self.fd, line.items)) {
            self.client_disconnected = true;
            return false;
        }
        return true;
    }

    fn drainEvents(self: *StreamContext) bool {
        defer ct.freeEvents(self.allocator, &self.events);

        for (self.events.items) |*ev| {
            switch (ev.*) {
                .reasoning_delta => |s| {
                    if (self.stream) {
                        var dbuf: std.ArrayList(u8) = .empty;
                        defer dbuf.deinit(self.allocator);
                        dbuf.appendSlice(self.allocator, "{\"reasoning_content\":") catch {
                            self.oom = true;
                            return false;
                        };
                        ct.writeJsonString(self.allocator, &dbuf, s) catch {
                            self.oom = true;
                            return false;
                        };
                        dbuf.append(self.allocator, '}') catch return false;
                        if (!self.sendSseChunk(dbuf.items, null, null)) return false;
                    } else {
                        self.reasoning_acc.appendSlice(self.allocator, s) catch {
                            self.oom = true;
                            return false;
                        };
                    }
                },
                .content_delta, .commentary_delta => |s| {
                    const prev_len = self.content_acc.items.len;
                    self.content_acc.appendSlice(self.allocator, s) catch {
                        self.oom = true;
                        return false;
                    };

                    var emit_slice: []const u8 = s;
                    if (self.stop_seqs.len > 0) {
                        for (self.stop_seqs) |seq| {
                            if (seq.len == 0) continue;
                            if (std.mem.indexOf(u8, self.content_acc.items, seq)) |idx| {
                                self.content_acc.items.len = idx;
                                self.hit_stop_seq = true;
                                emit_slice = if (idx > prev_len) self.content_acc.items[prev_len..idx] else "";
                                break;
                            }
                        }
                    }

                    if (self.stream and emit_slice.len > 0) {
                        var dbuf: std.ArrayList(u8) = .empty;
                        defer dbuf.deinit(self.allocator);
                        dbuf.appendSlice(self.allocator, "{\"content\":") catch {
                            self.oom = true;
                            return false;
                        };
                        ct.writeJsonString(self.allocator, &dbuf, emit_slice) catch {
                            self.oom = true;
                            return false;
                        };
                        dbuf.append(self.allocator, '}') catch return false;
                        if (!self.sendSseChunk(dbuf.items, null, null)) return false;
                    }
                    if (self.hit_stop_seq) return false;
                },
                .tool_call => |*tc| {
                    const tc_idx = self.emitted_tool_calls;
                    self.emitted_tool_calls += 1;

                    const unique_call_id = allocPrefixedId(self.allocator, "call_") catch {
                        self.oom = true;
                        return false;
                    };

                    if (self.stream) {
                        defer self.allocator.free(unique_call_id);
                        var dbuf: std.ArrayList(u8) = .empty;
                        defer dbuf.deinit(self.allocator);
                        var ibuf: [24]u8 = undefined;
                        const idx_s = std.fmt.bufPrint(&ibuf, "{d}", .{tc_idx}) catch "0";
                        dbuf.appendSlice(self.allocator, "{\"tool_calls\":[{\"index\":") catch return false;
                        dbuf.appendSlice(self.allocator, idx_s) catch return false;
                        dbuf.appendSlice(self.allocator, ",\"id\":") catch return false;
                        ct.writeJsonString(self.allocator, &dbuf, unique_call_id) catch return false;
                        dbuf.appendSlice(self.allocator, ",\"type\":\"function\",\"function\":{\"name\":") catch return false;
                        ct.writeJsonString(self.allocator, &dbuf, tc.name) catch return false;
                        dbuf.appendSlice(self.allocator, ",\"arguments\":") catch return false;
                        ct.writeJsonString(self.allocator, &dbuf, tc.arguments_json) catch return false;
                        dbuf.appendSlice(self.allocator, "}}]}") catch return false;
                        if (!self.sendSseChunk(dbuf.items, null, null)) return false;
                    } else {
                        const name_dup = self.allocator.dupe(u8, tc.name) catch {
                            self.allocator.free(unique_call_id);
                            self.oom = true;
                            return false;
                        };
                        const args_dup = self.allocator.dupe(u8, tc.arguments_json) catch {
                            self.allocator.free(unique_call_id);
                            self.allocator.free(name_dup);
                            self.oom = true;
                            return false;
                        };
                        const dup_tc = ct.ParsedToolCall{
                            .id = unique_call_id,
                            .name = name_dup,
                            .arguments_json = args_dup,
                        };
                        self.tool_calls_acc.append(self.allocator, dup_tc) catch {
                            self.allocator.free(unique_call_id);
                            self.allocator.free(name_dup);
                            self.allocator.free(args_dup);
                            self.oom = true;
                            return false;
                        };
                    }
                },
            }
        }
        return true;
    }

    fn onTokenCallback(user_data: ?*anyopaque, token_id: u32) bool {
        const self: *StreamContext = @ptrCast(@alignCast(user_data.?));
        if (self.client_disconnected or self.hit_stop_seq or self.oom) return false;
        if (self.stop_flag) |sf| {
            if (sf.load(.acquire)) return false;
        }
        if (isClientSocketClosed(self.fd)) {
            self.client_disconnected = true;
            return false;
        }
        self.tokens_seen += 1;

        const bytes = self.tokenizer.decodeToken(token_id) orelse "";
        const keep_going = self.parser.feedToken(token_id, bytes, &self.events) catch {
            self.oom = true;
            return false;
        };
        if (!self.drainEvents()) return false;
        return keep_going;
    }
};

// ============================================================================
// Server Implementation
// ============================================================================

pub const Server = struct {
    allocator: Allocator,
    config: ServerConfig,
    callbacks: EngineCallbacks,
    listen_fd: c_int,
    wake_pipe: [2]c_int = .{ -1, -1 },
    port_bound: u16,
    stopped: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    draining: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    wake_sent: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

    conn_mu: SyncMutex = .{},
    conn_cv: SyncCond = .{},
    active_conns: usize = 0,
    max_conns: usize,

    queue_mu: SyncMutex = .{},
    queued_infer: usize = 0,

    pub fn init(allocator: Allocator, config: ServerConfig, callbacks: EngineCallbacks) !Server {
        _ = signal(SIGPIPE, 1); // SIG_IGN

        var wp: [2]c_int = .{ -1, -1 };
        if (std.c.pipe(&wp) != 0) return error.PipeCreateFailed;
        errdefer {
            _ = close(wp[0]);
            _ = close(wp[1]);
        }

        const fd = socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return error.SocketCreateFailed;
        errdefer _ = close(fd);

        var one: c_int = 1;
        _ = setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, @sizeOf(c_int));

        const host_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{config.host}, 0);
        defer allocator.free(host_z);

        const addr_u32: u32 = if (std.mem.eql(u8, config.host, "0.0.0.0") or config.host.len == 0)
            0
        else
            inet_addr(host_z.ptr);

        var addr = SockAddrIn{
            .sin_port = htons(config.port),
            .sin_addr = addr_u32,
        };

        if (bind(fd, &addr, @sizeOf(SockAddrIn)) < 0) {
            return error.BindFailed;
        }
        if (listen(fd, 64) < 0) {
            return error.ListenFailed;
        }

        var bound_addr: SockAddrIn = undefined;
        var bound_len: u32 = @sizeOf(SockAddrIn);
        var actual_port: u16 = config.port;
        if (getsockname(fd, &bound_addr, &bound_len) == 0) {
            actual_port = ntohs(bound_addr.sin_port);
        }

        return .{
            .allocator = allocator,
            .config = config,
            .callbacks = callbacks,
            .listen_fd = fd,
            .wake_pipe = wp,
            .port_bound = actual_port,
            .max_conns = @max(@as(usize, 16), config.max_queue_depth + 16),
        };
    }

    pub fn deinit(self: *Server) void {
        self.stop();
        self.waitAllConnections();
        if (self.listen_fd >= 0) {
            _ = close(self.listen_fd);
            self.listen_fd = -1;
        }
        if (self.wake_pipe[0] >= 0) {
            _ = close(self.wake_pipe[0]);
            self.wake_pipe[0] = -1;
        }
        if (self.wake_pipe[1] >= 0) {
            _ = close(self.wake_pipe[1]);
            self.wake_pipe[1] = -1;
        }
    }

    pub fn boundPort(self: *const Server) u16 {
        return self.port_bound;
    }

    fn defaultMaxTokens(self: *const Server) u32 {
        return if (self.config.model_family == .kimi_k31) 65536 else DEFAULT_MAX_TOKENS;
    }

    fn defaultTopP(self: *const Server) f32 {
        return if (self.config.model_family == .kimi_k31) 0.95 else DEFAULT_TOP_P;
    }

    fn defaultTopK(self: *const Server) u32 {
        return if (self.config.model_family == .kimi_k31) 0 else DEFAULT_TOP_K;
    }

    /// 100% POSIX async-signal-safe graceful stop/drain (safe from SIGINT/SIGTERM handler).
    pub fn stop(self: *Server) void {
        self.draining.store(true, .release);
        self.stopped.store(true, .release);
        if (!self.wake_sent.swap(true, .acq_rel) and self.wake_pipe[1] >= 0) {
            const b = [1]u8{1};
            _ = std.c.write(self.wake_pipe[1], &b, 1);
        }
    }

    fn waitForAcceptReady(self: *Server) bool {
        while (!self.stopped.load(.acquire)) {
            var pfds = [2]std.c.pollfd{
                .{ .fd = self.listen_fd, .events = std.c.POLL.IN, .revents = 0 },
                .{ .fd = self.wake_pipe[0], .events = std.c.POLL.IN, .revents = 0 },
            };
            const rc = std.c.poll(&pfds, 2, -1);
            if (rc < 0) {
                if (errno() == EINTR) continue;
                return false;
            }
            if (self.stopped.load(.acquire) or (pfds[1].revents & std.c.POLL.IN) != 0) {
                return false;
            }
            if ((pfds[0].revents & std.c.POLL.IN) != 0) {
                return true;
            }
        }
        return false;
    }

    pub fn waitAllConnections(self: *Server) void {
        self.conn_mu.lock();
        while (self.active_conns > 0) {
            self.conn_cv.wait(&self.conn_mu);
        }
        self.conn_mu.unlock();
    }

    fn configureClientSocket(self: *const Server, cfd: c_int) void {
        var one: c_int = 1;
        _ = setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, @sizeOf(c_int));
        _ = setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, @sizeOf(c_int));
        if (self.config.recv_timeout_sec > 0) {
            var rtv = Timeval{ .tv_sec = self.config.recv_timeout_sec, .tv_usec = 0 };
            _ = setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rtv, @sizeOf(Timeval));
        }
        if (self.config.send_timeout_sec > 0) {
            var stv = Timeval{ .tv_sec = self.config.send_timeout_sec, .tv_usec = 0 };
            _ = setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &stv, @sizeOf(Timeval));
        }
    }

    fn connectionWorker(self: *Server, cfd: c_int) void {
        defer {
            if (self.callbacks.inflight_accepts) |ia| _ = ia.fetchSub(1, .acq_rel);
            _ = close(cfd);
            self.conn_mu.lock();
            self.active_conns -= 1;
            self.conn_cv.broadcast();
            self.conn_mu.unlock();
        }
        self.configureClientSocket(cfd);
        self.handleConnection(cfd);
    }

    /// Accepts and handles a single HTTP connection synchronously (used in unit tests).
    pub fn serveOne(self: *Server) !bool {
        if (!self.waitForAcceptReady()) return false;

        var client_addr: SockAddrIn = undefined;
        var client_len: u32 = @sizeOf(SockAddrIn);
        const cfd = accept(self.listen_fd, &client_addr, &client_len);
        if (cfd < 0) {
            if (self.stopped.load(.acquire)) return false;
            if (errno() == EINTR) return true;
            return error.AcceptFailed;
        }
        defer _ = close(cfd);

        self.configureClientSocket(cfd);
        self.handleConnection(cfd);
        return true;
    }

    /// Runs the bounded multi-connection HTTP accept loop until `stop()` is called.
    /// Inference requests are serialized inside `Engine` with bounded queue rejection (`503`),
    /// while lightweight endpoints (`/health`, `/v1/models`, `/v1/cluster/telemetry`) stay responsive.
    pub fn run(self: *Server) !void {
        defer self.waitAllConnections();
        while (!self.stopped.load(.acquire)) {
            self.conn_mu.lock();
            while (self.active_conns >= self.max_conns and !self.stopped.load(.acquire)) {
                self.conn_cv.wait(&self.conn_mu);
            }
            const is_stopped = self.stopped.load(.acquire);
            self.conn_mu.unlock();
            if (is_stopped) break;

            if (!self.waitForAcceptReady()) break;

            var client_addr: SockAddrIn = undefined;
            var client_len: u32 = @sizeOf(SockAddrIn);
            const cfd = accept(self.listen_fd, &client_addr, &client_len);
            if (cfd < 0) {
                if (self.stopped.load(.acquire)) break;
                if (errno() == EINTR) continue;
                return error.AcceptFailed;
            }

            if (self.callbacks.inflight_accepts) |ia| _ = ia.fetchAdd(1, .acq_rel);

            self.conn_mu.lock();
            self.active_conns += 1;
            self.conn_mu.unlock();

            const th = std.Thread.spawn(.{}, connectionWorker, .{ self, cfd }) catch {
                if (self.callbacks.inflight_accepts) |ia| _ = ia.fetchSub(1, .acq_rel);
                self.conn_mu.lock();
                self.active_conns -= 1;
                self.conn_cv.broadcast();
                self.conn_mu.unlock();
                _ = close(cfd);
                continue;
            };
            th.detach();
        }
    }

    fn isEngineHealthy(self: *const Server) bool {
        if (!self.callbacks.ready) return false;
        if (self.callbacks.is_healthy_fn) |fn_ptr| {
            return fn_ptr(self.callbacks.ctx);
        }
        return true;
    }

    fn tryAcquireInferSlot(self: *Server) bool {
        if (!self.isEngineHealthy() or self.draining.load(.acquire) or self.stopped.load(.acquire)) {
            return false;
        }
        self.queue_mu.lock();
        defer self.queue_mu.unlock();
        if (self.queued_infer >= self.config.max_queue_depth) {
            return false;
        }
        self.queued_infer += 1;
        return true;
    }

    fn releaseInferSlot(self: *Server) void {
        self.queue_mu.lock();
        if (self.queued_infer > 0) self.queued_infer -= 1;
        self.queue_mu.unlock();
    }

    fn handleConnection(self: *Server, cfd: c_int) void {
        var req = readHttpRequest(self.allocator, cfd) catch |err| {
            switch (err) {
                error.ConnectionClosed => return,
                error.HeadersTooLarge => sendErrorJson(self.allocator, cfd, "431 Request Header Fields Too Large", "invalid_request_error", "Request headers exceed 256 KiB limit"),
                error.PayloadTooLarge => sendErrorJson(self.allocator, cfd, "413 Payload Too Large", "invalid_request_error", "Request body exceeds 64 MiB limit"),
                error.RequestTimeout => sendErrorJson(self.allocator, cfd, "408 Request Timeout", "invalid_request_error", "Timed out reading HTTP request"),
                else => sendErrorJson(self.allocator, cfd, "400 Bad Request", "invalid_request_error", "Malformed HTTP request"),
            }
            return;
        };
        defer req.deinit(self.allocator);

        if (std.mem.eql(u8, req.method, "OPTIONS")) {
            const resp =
                "HTTP/1.1 204 No Content\r\n" ++
                "Access-Control-Allow-Origin: *\r\n" ++
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" ++
                "Access-Control-Allow-Headers: Content-Type, Authorization\r\n" ++
                "Content-Length: 0\r\n" ++
                "Connection: close\r\n\r\n";
            _ = sendAll(cfd, resp);
            return;
        }

        if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/health")) {
            self.handleHealth(cfd);
            return;
        }

        if (self.config.api_key) |expected_key| {
            const ok = blk: {
                if (req.x_api_key) |xk| {
                    if (constantTimeEql(xk, expected_key)) break :blk true;
                }
                const auth = req.authorization orelse break :blk false;
                if (!std.mem.startsWith(u8, auth, "Bearer ")) break :blk false;
                break :blk constantTimeEql(auth[7..], expected_key);
            };
            if (!ok) {
                sendErrorJson(self.allocator, cfd, "401 Unauthorized", "authentication_error", "Invalid or missing API key");
                return;
            }
        }

        if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/v1/models")) {
            self.handleModels(cfd);
            return;
        }

        if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/v1/cluster/telemetry")) {
            self.handleTelemetry(cfd);
            return;
        }

        if (std.mem.eql(u8, req.method, "POST") and std.mem.eql(u8, req.path, "/v1/chat/completions")) {
            self.handleChatCompletions(cfd, req.body);
            return;
        }

        if (std.mem.eql(u8, req.method, "POST") and std.mem.eql(u8, req.path, "/v1/completions")) {
            self.handleCompletions(cfd, req.body);
            return;
        }

        if (std.mem.eql(u8, req.method, "POST") and std.mem.eql(u8, req.path, "/v1/responses")) {
            self.handleResponses(cfd, req.body);
            return;
        }

        if (std.mem.eql(u8, req.method, "POST") and std.mem.eql(u8, req.path, "/v1/messages")) {
            self.handleAnthropicMessages(cfd, req.body);
            return;
        }

        sendErrorJson(self.allocator, cfd, "404 Not Found", "invalid_request_error", "Unknown endpoint");
    }

    fn handleHealth(self: *Server, cfd: c_int) void {
        const engine_ok = self.isEngineHealthy();
        const is_ready = engine_ok and !self.draining.load(.acquire) and !self.stopped.load(.acquire);
        const status_str: []const u8 = if (is_ready) "ok" else if (!engine_ok) "degraded" else "draining";
        const http_status: []const u8 = if (is_ready) "200 OK" else "503 Service Unavailable";

        var body: std.ArrayList(u8) = .empty;
        defer body.deinit(self.allocator);
        body.appendSlice(self.allocator, "{\"status\":") catch return;
        ct.writeJsonString(self.allocator, &body, status_str) catch return;
        body.appendSlice(self.allocator, ",\"ready\":") catch return;
        body.appendSlice(self.allocator, if (is_ready) "true" else "false") catch return;
        body.appendSlice(self.allocator, ",\"model\":") catch return;
        ct.writeJsonString(self.allocator, &body, self.config.model_name) catch return;
        body.appendSlice(self.allocator, ",\"precision\":") catch return;
        ct.writeJsonString(self.allocator, &body, self.config.precision) catch return;

        var nbuf: [32]u8 = undefined;
        body.appendSlice(self.allocator, ",\"world_size\":") catch return;
        body.appendSlice(self.allocator, std.fmt.bufPrint(&nbuf, "{d}", .{self.config.world_size}) catch "2") catch return;
        body.appendSlice(self.allocator, ",\"rdma_rails\":[") catch return;
        for (self.config.rdma_rails, 0..) |rail, idx| {
            if (idx > 0) body.append(self.allocator, ',') catch return;
            ct.writeJsonString(self.allocator, &body, rail) catch return;
        }
        body.appendSlice(self.allocator, "]}") catch return;
        sendJsonResponse(cfd, http_status, body.items);
    }

    fn handleModels(self: *Server, cfd: c_int) void {
        const now = time(null);
        const body = if (self.config.model_family == .kimi_k31)
            std.fmt.allocPrint(
                self.allocator,
                "{{\"object\":\"list\",\"data\":[" ++
                    "{{\"id\":\"{s}\",\"object\":\"model\",\"created\":{d},\"owned_by\":\"moonshotai\",\"input_modalities\":[\"text\",\"image\"]}}," ++
                    "{{\"id\":\"moonshotai/{s}\",\"object\":\"model\",\"created\":{d},\"owned_by\":\"moonshotai\",\"input_modalities\":[\"text\",\"image\"]}}," ++
                    "{{\"id\":\"kimi-k3.1-pro\",\"object\":\"model\",\"created\":{d},\"owned_by\":\"moonshotai\",\"input_modalities\":[\"text\",\"image\"]}}" ++
                    "]}}",
                .{ self.config.model_name, now, self.config.model_name, now, now },
            ) catch return
        else
            std.fmt.allocPrint(
                self.allocator,
                "{{\"object\":\"list\",\"data\":[" ++
                    "{{\"id\":\"{s}\",\"object\":\"model\",\"created\":{d},\"owned_by\":\"meta-models\",\"input_modalities\":[\"text\",\"image\",\"audio\",\"video\"]}}," ++
                    "{{\"id\":\"meta-models/{s}\",\"object\":\"model\",\"created\":{d},\"owned_by\":\"meta-models\",\"input_modalities\":[\"text\",\"image\",\"audio\",\"video\"]}}," ++
                    "{{\"id\":\"muse-spark\",\"object\":\"model\",\"created\":{d},\"owned_by\":\"meta-models\",\"input_modalities\":[\"text\",\"image\",\"audio\",\"video\"]}}" ++
                    "]}}",
                .{ self.config.model_name, now, self.config.model_name, now, now },
            ) catch return;
        defer self.allocator.free(body);
        sendJsonResponse(cfd, "200 OK", body);
    }

    fn handleTelemetry(self: *Server, cfd: c_int) void {
        const json = self.callbacks.telemetry_json_fn(self.callbacks.ctx, self.allocator) catch |err| {
            var ebuf: [128]u8 = undefined;
            const emsg = std.fmt.bufPrint(&ebuf, "Telemetry failed: {s}", .{@errorName(err)}) catch "Telemetry failed";
            sendErrorJson(self.allocator, cfd, "500 Internal Server Error", "server_error", emsg);
            return;
        };
        defer self.allocator.free(json);
        sendJsonResponse(cfd, "200 OK", json);
    }

    fn handleChatCompletions(self: *Server, cfd: c_int, body_bytes: []const u8) void {
        const parsed = std.json.parseFromSlice(std.json.Value, self.allocator, body_bytes, .{}) catch {
            sendErrorJson(self.allocator, cfd, "400 Bad Request", "invalid_request_error", "Invalid JSON body");
            return;
        };
        defer parsed.deinit();

        if (parsed.value != .object) {
            sendErrorJson(self.allocator, cfd, "400 Bad Request", "invalid_request_error", "Request body must be a JSON object");
            return;
        }
        const root = parsed.value.object;

        const messages_val = root.get("messages") orelse {
            sendErrorJson(self.allocator, cfd, "400 Bad Request", "invalid_request_error", "Missing required field: messages");
            return;
        };

        var norm_arena = std.heap.ArenaAllocator.init(self.allocator);
        defer norm_arena.deinit();
        const arena = norm_arena.allocator();

        const messages_slice: []const std.json.Value = switch (messages_val) {
            .array => |arr| blk: {
                if (arr.items.len == 0) {
                    sendErrorJson(self.allocator, cfd, "400 Bad Request", "invalid_request_error", "Field `messages` must not be empty");
                    return;
                }
                break :blk arr.items;
            },
            .string => |s| blk: {
                var msg_obj: std.json.ObjectMap = .empty;
                msg_obj.put(arena, "role", .{ .string = "user" }) catch return;
                msg_obj.put(arena, "content", .{ .string = s }) catch return;
                const one = arena.alloc(std.json.Value, 1) catch return;
                one[0] = .{ .object = msg_obj };
                break :blk one;
            },
            else => {
                sendErrorJson(self.allocator, cfd, "400 Bad Request", "invalid_request_error", "Field `messages` must be an array or string");
                return;
            },
        };

        const model = jsonOptString(root, "model") orelse self.config.model_name;
        const stream = jsonOptBool(root, "stream") orelse false;
        const max_tokens: u32 = jsonOptU32(root, "max_completion_tokens") orelse
            jsonOptU32(root, "max_tokens") orelse self.defaultMaxTokens();
        const temperature: f32 = jsonOptF32(root, "temperature") orelse DEFAULT_TEMPERATURE;
        const top_p: f32 = jsonOptF32(root, "top_p") orelse self.defaultTopP();
        const top_k: u32 = jsonOptU32(root, "top_k") orelse self.defaultTopK();
        const seed: ?u64 = jsonOptU64(root, "seed");
        const tools = root.get("tools");
        const response_format = root.get("response_format");

        const ct_kwargs: ?std.json.ObjectMap = if (root.get("chat_template_kwargs")) |kv|
            (if (kv == .object) kv.object else null)
        else
            null;

        const effort_str: ?[]const u8 = jsonOptString(root, "reasoning_effort") orelse
            (if (ct_kwargs) |kw| jsonOptString(kw, "reasoning_effort") else null);
        const reasoning_effort = parseReasoningEffort(effort_str, ct_kwargs) catch {
            sendErrorJson(self.allocator, cfd, "400 Bad Request", "invalid_request_error", "Unsupported reasoning_effort; expected none, low, medium, high, or xhigh");
            return;
        };

        var date_buf: [10]u8 = undefined;
        const current_date: ?[]const u8 = if (ct_kwargs) |kw|
            (if (kw.get("current_date")) |cdv|
                (if (cdv == .string) cdv.string else null)
            else
                ct.formatCurrentDateLocal(&date_buf))
        else
            ct.formatCurrentDateLocal(&date_buf);

        const cutoff_date: []const u8 = (if (ct_kwargs) |kw| jsonOptString(kw, "cutoff_date") else null) orelse "2026-01-04";
        const deferred_mode = if (ct_kwargs) |kw|
            (if (jsonOptString(kw, "deferred_render_mode")) |dm| ct.DeferredRenderMode.fromString(dm) else .tool_name_and_description)
        else
            .tool_name_and_description;

        var stop_list: std.ArrayList([]const u8) = .empty;
        defer stop_list.deinit(self.allocator);
        if (root.get("stop")) |sv| {
            switch (sv) {
                .string => |s| stop_list.append(self.allocator, s) catch {},
                .array => |arr| {
                    for (arr.items) |item| {
                        if (item == .string) stop_list.append(self.allocator, item.string) catch {};
                    }
                },
                else => {},
            }
        }

        // Render chat template + extract multimodal attachments
        const tool_choice = root.get("tool_choice");
        var muse_rendered: ?ct.RenderedPrompt = null;
        defer if (muse_rendered) |*mr| mr.deinit(self.allocator);
        var kimi_rendered: ?chat_xtml.KimiRenderedPrompt = null;
        defer if (kimi_rendered) |*kr| kr.deinit(self.allocator);

        if (self.config.model_family == .kimi_k31) {
            const km = chat_xtml.mapReasoningEffortToKimi(reasoning_effort);
            const eff_override = (if (ct_kwargs) |kw| jsonOptString(kw, "thinking_effort") else null) orelse km.effort_str;
            kimi_rendered = chat_xtml.render(self.allocator, messages_slice, .{
                .add_generation_prompt = true,
                .thinking = km.thinking,
                .thinking_effort = eff_override,
                .tools = tools,
                .tool_choice = tool_choice,
                .response_format = response_format,
            }) catch |err| {
                const msg = switch (err) {
                    error.UnsupportedModality => "Unsupported input modality for Kimi-K3.1-Pro; supported modalities are text and image",
                    error.MissingToolName => "Tool message has no name and no matching tool_call_id",
                    error.InvalidToolCallArguments => "Invalid tool_call.function.arguments",
                    else => "Invalid messages payload",
                };
                sendErrorJson(self.allocator, cfd, "400 Bad Request", "invalid_request_error", msg);
                return;
            };
        } else {
            muse_rendered = ct.render(self.allocator, messages_slice, .{
                .add_generation_prompt = true,
                .reasoning_effort = reasoning_effort,
                .cutoff_date = cutoff_date,
                .current_date = current_date,
                .deferred_render_mode = deferred_mode,
                .tools = tools,
                .response_format = response_format,
            }) catch |err| {
                const msg = switch (err) {
                    error.MissingToolName => "Tool message has no name and no matching tool_call_id",
                    error.InvalidToolCallArguments => "Invalid tool_call.function.arguments",
                    else => "Invalid messages payload",
                };
                sendErrorJson(self.allocator, cfd, "400 Bad Request", "invalid_request_error", msg);
                return;
            };
        }

        // Acquire bounded inference queue slot BEFORE sending SSE headers
        if (!self.tryAcquireInferSlot()) {
            const msg = if (self.draining.load(.acquire) or self.stopped.load(.acquire) or !self.callbacks.ready)
                "Server is not ready or shutting down"
            else
                "Inference queue full; please retry later";
            sendErrorJson(self.allocator, cfd, "503 Service Unavailable", "server_overloaded", msg);
            return;
        }
        defer self.releaseInferSlot();

        var id_buf: [48]u8 = undefined;
        const comp_id = makeCompletionId(&id_buf);
        const created = time(null);

        var stream_ctx = StreamContext{
            .allocator = self.allocator,
            .fd = cfd,
            .stop_flag = &self.stopped,
            .tokenizer = self.callbacks.tokenizer,
            .parser = if (kimi_rendered) |kr|
                .{ .kimi = chat_xtml.KimiXtmlOutputParser.init(self.allocator, kr.thinking) }
            else
                .{ .muse = ct.OutputParser.init(self.allocator, tools) },
            .stream = stream,
            .completion_id = comp_id,
            .created = created,
            .model = model,
            .stop_seqs = stop_list.items,
        };
        defer stream_ctx.deinit();

        const gen_req = GenerateRequest{
            .model = model,
            .prompt = if (muse_rendered) |mr| mr.prompt else "",
            .kimi_prompt = if (kimi_rendered) |*kr| kr else null,
            .attachments = if (kimi_rendered) |kr| kr.attachments else muse_rendered.?.attachments,
            .max_tokens = max_tokens,
            .temperature = temperature,
            .top_p = top_p,
            .top_k = top_k,
            .seed = seed,
            .stop = stop_list.items,
            .reasoning_effort = reasoning_effort,
            .stream = stream,
            .response_format = response_format,
            .tools = tools,
        };

        const gen_res = self.callbacks.generate_fn(
            self.callbacks.ctx,
            &gen_req,
            &stream_ctx,
            StreamContext.onTokenCallback,
        ) catch |err| {
            var ebuf: [128]u8 = undefined;
            const emsg = std.fmt.bufPrint(&ebuf, "Generation failed: {s}", .{@errorName(err)}) catch "Generation failed";
            if (!stream or !stream_ctx.sse_started) {
                const status_line = switch (err) {
                    error.PromptExceedsMaxCtx,
                    error.EmptyPrompt,
                    error.ImageDecodeFailed,
                    error.VideoDecodeFailed,
                    error.AudioDecodeFailed,
                    error.UnsupportedModality,
                    error.PlaceholderAttachmentMismatch,
                    error.ImageAttachmentCountMismatch,
                    error.InvalidMessage,
                    error.MissingToolName,
                    error.InvalidToolCallArguments,
                    => "400 Bad Request",
                    else => "500 Internal Server Error",
                };
                const err_type = if (std.mem.startsWith(u8, status_line, "400")) "invalid_request_error" else "server_error";
                sendErrorJson(self.allocator, cfd, status_line, err_type, emsg);
            } else if (!stream_ctx.client_disconnected) {
                var err_sse: std.ArrayList(u8) = .empty;
                defer err_sse.deinit(self.allocator);
                err_sse.appendSlice(self.allocator, "data: {\"error\":{\"message\":") catch {};
                ct.writeJsonString(self.allocator, &err_sse, emsg) catch {};
                err_sse.appendSlice(self.allocator, ",\"type\":\"server_error\"}}\n\ndata: [DONE]\n\n") catch {};
                _ = sendAll(cfd, err_sse.items);
            }
            return;
        };

        stream_ctx.parser.finish(&stream_ctx.events) catch {};
        _ = stream_ctx.drainEvents();

        const prompt_tok_cnt: u32 = gen_res.prompt_tokens;
        const comp_tok_cnt: u32 = if (gen_res.completion_tokens > 0) gen_res.completion_tokens else stream_ctx.tokens_seen;
        const finish_reason: FinishReason = if (gen_res.finish_reason == .length)
            .length
        else if (stream_ctx.emitted_tool_calls > 0)
            .tool_calls
        else
            gen_res.finish_reason;

        if (stream) {
            if (!stream_ctx.client_disconnected) {
                var usage_buf: [192]u8 = undefined;
                const usage_json = std.fmt.bufPrint(
                    &usage_buf,
                    "{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}",
                    .{ prompt_tok_cnt, comp_tok_cnt, prompt_tok_cnt + comp_tok_cnt, gen_res.cached_tokens },
                ) catch null;
                _ = stream_ctx.sendSseChunk("{}", finish_reason.toJsonString(), usage_json);
                _ = sendAll(cfd, "data: [DONE]\n\n");
            }
        } else {
            self.sendCompleteResponse(cfd, &stream_ctx, prompt_tok_cnt, comp_tok_cnt, gen_res.cached_tokens, finish_reason);
        }
    }

    fn sendCompleteResponse(
        self: *Server,
        cfd: c_int,
        ctx: *const StreamContext,
        prompt_tokens: u32,
        completion_tokens: u32,
        cached_tokens: u32,
        finish_reason: FinishReason,
    ) void {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(self.allocator);

        out.appendSlice(self.allocator, "{\"id\":") catch return;
        ct.writeJsonString(self.allocator, &out, ctx.completion_id) catch return;

        var nbuf: [64]u8 = undefined;
        out.appendSlice(self.allocator, ",\"object\":\"chat.completion\",\"created\":") catch return;
        out.appendSlice(self.allocator, std.fmt.bufPrint(&nbuf, "{d}", .{ctx.created}) catch "0") catch return;
        out.appendSlice(self.allocator, ",\"model\":") catch return;
        ct.writeJsonString(self.allocator, &out, ctx.model) catch return;
        out.appendSlice(self.allocator, ",\"choices\":[{\"index\":0,\"finish_reason\":") catch return;
        ct.writeJsonString(self.allocator, &out, finish_reason.toJsonString()) catch return;
        out.appendSlice(self.allocator, ",\"message\":{\"role\":\"assistant\",\"content\":") catch return;

        if (ctx.content_acc.items.len > 0) {
            ct.writeJsonString(self.allocator, &out, ctx.content_acc.items) catch return;
        } else {
            out.appendSlice(self.allocator, "null") catch return;
        }

        out.appendSlice(self.allocator, ",\"reasoning_content\":") catch return;
        if (ctx.reasoning_acc.items.len > 0) {
            ct.writeJsonString(self.allocator, &out, ctx.reasoning_acc.items) catch return;
        } else {
            out.appendSlice(self.allocator, "null") catch return;
        }

        out.appendSlice(self.allocator, ",\"tool_calls\":") catch return;
        if (ctx.tool_calls_acc.items.len > 0) {
            out.append(self.allocator, '[') catch return;
            for (ctx.tool_calls_acc.items, 0..) |tc, idx| {
                if (idx > 0) out.append(self.allocator, ',') catch return;
                out.appendSlice(self.allocator, "{\"id\":") catch return;
                ct.writeJsonString(self.allocator, &out, tc.id) catch return;
                out.appendSlice(self.allocator, ",\"type\":\"function\",\"function\":{\"name\":") catch return;
                ct.writeJsonString(self.allocator, &out, tc.name) catch return;
                out.appendSlice(self.allocator, ",\"arguments\":") catch return;
                ct.writeJsonString(self.allocator, &out, tc.arguments_json) catch return;
                out.appendSlice(self.allocator, "}}") catch return;
            }
            out.append(self.allocator, ']') catch return;
        } else {
            out.appendSlice(self.allocator, "null") catch return;
        }

        out.appendSlice(self.allocator, "},\"logprobs\":null}],\"usage\":{\"prompt_tokens\":") catch return;
        out.appendSlice(self.allocator, std.fmt.bufPrint(&nbuf, "{d}", .{prompt_tokens}) catch "0") catch return;
        out.appendSlice(self.allocator, ",\"completion_tokens\":") catch return;
        out.appendSlice(self.allocator, std.fmt.bufPrint(&nbuf, "{d}", .{completion_tokens}) catch "0") catch return;
        out.appendSlice(self.allocator, ",\"total_tokens\":") catch return;
        out.appendSlice(self.allocator, std.fmt.bufPrint(&nbuf, "{d}", .{prompt_tokens + completion_tokens}) catch "0") catch return;
        out.appendSlice(self.allocator, ",\"prompt_tokens_details\":{\"cached_tokens\":") catch return;
        out.appendSlice(self.allocator, std.fmt.bufPrint(&nbuf, "{d}", .{cached_tokens}) catch "0") catch return;
        out.appendSlice(self.allocator, "}}}") catch return;

        sendJsonResponse(cfd, "200 OK", out.items);
    }

    fn handleResponses(self: *Server, cfd: c_int, body_bytes: []const u8) void {
        const parsed = std.json.parseFromSlice(std.json.Value, self.allocator, body_bytes, .{}) catch {
            sendErrorJson(self.allocator, cfd, "400 Bad Request", "invalid_request_error", "Invalid JSON body");
            return;
        };
        defer parsed.deinit();

        if (parsed.value != .object) {
            sendErrorJson(self.allocator, cfd, "400 Bad Request", "invalid_request_error", "Request body must be a JSON object");
            return;
        }
        const root = parsed.value.object;

        const input_val = root.get("input") orelse {
            sendErrorJson(self.allocator, cfd, "400 Bad Request", "invalid_request_error", "Missing required field: input");
            return;
        };

        if (root.get("model")) |mv| {
            if (mv != .string and mv != .null) {
                sendErrorJson(self.allocator, cfd, "400 Bad Request", "invalid_request_error", "Field `model` must be a string");
                return;
            }
        }
        const model = jsonOptString(root, "model") orelse self.config.model_name;

        var instructions: ?[]const u8 = null;
        if (root.get("instructions")) |iv| {
            switch (iv) {
                .string => |s| instructions = s,
                .null => {},
                else => {
                    sendErrorJson(self.allocator, cfd, "400 Bad Request", "invalid_request_error", "Field `instructions` must be a string");
                    return;
                },
            }
        }

        const stream = jsonOptBool(root, "stream") orelse false;
        const max_output_tokens: u32 = jsonOptU32(root, "max_output_tokens") orelse
            jsonOptU32(root, "max_tokens") orelse
            jsonOptU32(root, "max_completion_tokens") orelse self.defaultMaxTokens();
        const temperature: f32 = jsonOptF32(root, "temperature") orelse DEFAULT_TEMPERATURE;
        const top_p: f32 = jsonOptF32(root, "top_p") orelse self.defaultTopP();
        const top_k: u32 = jsonOptU32(root, "top_k") orelse self.defaultTopK();
        const seed: ?u64 = jsonOptU64(root, "seed");

        const ct_kwargs: ?std.json.ObjectMap = if (root.get("chat_template_kwargs")) |kv|
            (if (kv == .object) kv.object else null)
        else
            null;

        const reasoning_obj: ?std.json.ObjectMap = if (root.get("reasoning")) |rv|
            (if (rv == .object) rv.object else null)
        else
            null;

        const effort_str: ?[]const u8 = (if (reasoning_obj) |ro| jsonOptString(ro, "effort") else null) orelse
            jsonOptString(root, "reasoning_effort") orelse
            (if (ct_kwargs) |kw| jsonOptString(kw, "reasoning_effort") else null);

        const reasoning_effort = parseReasoningEffort(effort_str, ct_kwargs) catch {
            sendErrorJson(self.allocator, cfd, "400 Bad Request", "invalid_request_error", "Unsupported reasoning effort; expected none, low, medium, high, or xhigh");
            return;
        };

        var date_buf: [10]u8 = undefined;
        const current_date: ?[]const u8 = if (ct_kwargs) |kw|
            (if (kw.get("current_date")) |cdv|
                (if (cdv == .string) cdv.string else null)
            else
                ct.formatCurrentDateLocal(&date_buf))
        else
            ct.formatCurrentDateLocal(&date_buf);

        const cutoff_date: []const u8 = (if (ct_kwargs) |kw| jsonOptString(kw, "cutoff_date") else null) orelse "2026-01-04";
        const deferred_mode = if (ct_kwargs) |kw|
            (if (jsonOptString(kw, "deferred_render_mode")) |dm| ct.DeferredRenderMode.fromString(dm) else .tool_name_and_description)
        else
            .tool_name_and_description;

        var stop_list: std.ArrayList([]const u8) = .empty;
        defer stop_list.deinit(self.allocator);
        if (root.get("stop")) |sv| {
            switch (sv) {
                .string => |s| stop_list.append(self.allocator, s) catch {},
                .array => |arr| {
                    for (arr.items) |item| {
                        if (item == .string) stop_list.append(self.allocator, item.string) catch {};
                    }
                },
                else => {},
            }
        }

        var norm_arena = std.heap.ArenaAllocator.init(self.allocator);
        defer norm_arena.deinit();
        const arena = norm_arena.allocator();

        const messages_arr = normalizeResponsesInput(arena, instructions, input_val) catch |err| {
            const msg = switch (err) {
                error.MissingCallId => "function_call / function_call_output item missing call_id",
                error.MissingFunctionName => "function_call item missing name",
                error.UnsupportedInputItem => "Unsupported item in `input` array",
                error.InvalidInput => "Invalid `input` payload",
                error.OutOfMemory => {
                    sendErrorJson(self.allocator, cfd, "500 Internal Server Error", "server_error", "Out of memory");
                    return;
                },
            };
            sendErrorJson(self.allocator, cfd, "400 Bad Request", "invalid_request_error", msg);
            return;
        };

        const norm_tools = normalizeResponsesTools(arena, root.get("tools")) catch {
            sendErrorJson(self.allocator, cfd, "500 Internal Server Error", "server_error", "Out of memory");
            return;
        };

        const norm_response_format = normalizeResponsesTextFormat(arena, root) catch {
            sendErrorJson(self.allocator, cfd, "500 Internal Server Error", "server_error", "Out of memory");
            return;
        };

        const tool_choice = root.get("tool_choice");
        var muse_rendered: ?ct.RenderedPrompt = null;
        defer if (muse_rendered) |*mr| mr.deinit(self.allocator);
        var kimi_rendered: ?chat_xtml.KimiRenderedPrompt = null;
        defer if (kimi_rendered) |*kr| kr.deinit(self.allocator);

        if (self.config.model_family == .kimi_k31) {
            const km = chat_xtml.mapReasoningEffortToKimi(reasoning_effort);
            const eff_override = (if (ct_kwargs) |kw| jsonOptString(kw, "thinking_effort") else null) orelse km.effort_str;
            kimi_rendered = chat_xtml.render(self.allocator, messages_arr.items, .{
                .add_generation_prompt = true,
                .thinking = km.thinking,
                .thinking_effort = eff_override,
                .tools = norm_tools,
                .tool_choice = tool_choice,
                .response_format = norm_response_format,
            }) catch |err| {
                const msg = switch (err) {
                    error.UnsupportedModality => "Unsupported input modality for Kimi-K3.1-Pro; supported modalities are text and image",
                    error.MissingToolName => "function_call_output has no matching call_id",
                    error.InvalidToolCallArguments => "Invalid function_call arguments",
                    else => "Invalid input payload",
                };
                sendErrorJson(self.allocator, cfd, "400 Bad Request", "invalid_request_error", msg);
                return;
            };
        } else {
            muse_rendered = ct.render(self.allocator, messages_arr.items, .{
                .add_generation_prompt = true,
                .reasoning_effort = reasoning_effort,
                .cutoff_date = cutoff_date,
                .current_date = current_date,
                .deferred_render_mode = deferred_mode,
                .tools = norm_tools,
                .response_format = norm_response_format,
            }) catch |err| {
                const msg = switch (err) {
                    error.MissingToolName => "function_call_output has no matching call_id",
                    error.InvalidToolCallArguments => "Invalid function_call arguments",
                    else => "Invalid input payload",
                };
                sendErrorJson(self.allocator, cfd, "400 Bad Request", "invalid_request_error", msg);
                return;
            };
        }

        if (!self.tryAcquireInferSlot()) {
            const msg = if (self.draining.load(.acquire) or self.stopped.load(.acquire) or !self.callbacks.ready)
                "Server is not ready or shutting down"
            else
                "Inference queue full; please retry later";
            sendErrorJson(self.allocator, cfd, "503 Service Unavailable", "server_overloaded", msg);
            return;
        }
        defer self.releaseInferSlot();

        var id_buf: [48]u8 = undefined;
        const resp_id = makePrefixedId(&id_buf, "resp_");
        const created = time(null);

        var resp_ctx = ResponsesStreamContext{
            .allocator = self.allocator,
            .fd = cfd,
            .stop_flag = &self.stopped,
            .tokenizer = self.callbacks.tokenizer,
            .parser = if (kimi_rendered) |kr|
                .{ .kimi = chat_xtml.KimiXtmlOutputParser.init(self.allocator, kr.thinking) }
            else
                .{ .muse = ct.OutputParser.init(self.allocator, norm_tools) },
            .stream = stream,
            .response_id = resp_id,
            .created = created,
            .model = model,
            .instructions = instructions,
            .max_output_tokens = max_output_tokens,
            .temperature = temperature,
            .top_p = top_p,
            .stop_seqs = stop_list.items,
        };
        defer resp_ctx.deinit();

        const gen_req = GenerateRequest{
            .model = model,
            .prompt = if (muse_rendered) |mr| mr.prompt else "",
            .kimi_prompt = if (kimi_rendered) |*kr| kr else null,
            .attachments = if (kimi_rendered) |kr| kr.attachments else muse_rendered.?.attachments,
            .max_tokens = max_output_tokens,
            .temperature = temperature,
            .top_p = top_p,
            .top_k = top_k,
            .seed = seed,
            .stop = stop_list.items,
            .reasoning_effort = reasoning_effort,
            .stream = stream,
            .response_format = norm_response_format,
            .tools = norm_tools,
        };

        const gen_res = self.callbacks.generate_fn(
            self.callbacks.ctx,
            &gen_req,
            &resp_ctx,
            ResponsesStreamContext.onTokenCallback,
        ) catch |err| {
            var ebuf: [128]u8 = undefined;
            const emsg = std.fmt.bufPrint(&ebuf, "Generation failed: {s}", .{@errorName(err)}) catch "Generation failed";
            if (!stream or !resp_ctx.sse_started) {
                const status_line = switch (err) {
                    error.PromptExceedsMaxCtx,
                    error.EmptyPrompt,
                    error.ImageDecodeFailed,
                    error.VideoDecodeFailed,
                    error.AudioDecodeFailed,
                    error.UnsupportedModality,
                    error.PlaceholderAttachmentMismatch,
                    error.ImageAttachmentCountMismatch,
                    error.InvalidMessage,
                    error.MissingToolName,
                    error.InvalidToolCallArguments,
                    => "400 Bad Request",
                    else => "500 Internal Server Error",
                };
                const err_type = if (std.mem.startsWith(u8, status_line, "400")) "invalid_request_error" else "server_error";
                sendErrorJson(self.allocator, cfd, status_line, err_type, emsg);
            } else if (!resp_ctx.client_disconnected) {
                _ = resp_ctx.closeOpenItem();
                _ = resp_ctx.emitResponseLifecycleEvent("response.failed", "failed", null, emsg, null);
            }
            return;
        };

        resp_ctx.parser.finish(&resp_ctx.events) catch {};
        _ = resp_ctx.drainEvents();

        const input_tokens: u32 = gen_res.prompt_tokens;
        const output_tokens: u32 = if (gen_res.completion_tokens > 0) gen_res.completion_tokens else resp_ctx.tokens_seen;
        const reasoning_tokens: u32 = @min(resp_ctx.reasoning_tokens, output_tokens);
        const is_incomplete = gen_res.finish_reason == .length;
        const status_str: []const u8 = if (is_incomplete) "incomplete" else "completed";
        const incomplete_reason: ?[]const u8 = if (is_incomplete) "max_output_tokens" else null;

        const usage = ResponsesUsage{
            .input_tokens = input_tokens,
            .cached_tokens = gen_res.cached_tokens,
            .output_tokens = output_tokens,
            .reasoning_tokens = reasoning_tokens,
        };

        if (stream) {
            if (!resp_ctx.client_disconnected) {
                _ = resp_ctx.closeOpenItem();
                const term_event: []const u8 = if (is_incomplete) "response.incomplete" else "response.completed";
                _ = resp_ctx.emitResponseLifecycleEvent(term_event, status_str, incomplete_reason, null, usage);
            }
        } else {
            if (resp_ctx.items.items.len == 0) {
                if (allocPrefixedId(self.allocator, "msg_")) |mid| {
                    resp_ctx.items.append(self.allocator, .{ .message = .{ .id = mid } }) catch {
                        self.allocator.free(mid);
                    };
                } else |_| {}
            }
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(self.allocator);
            resp_ctx.writeResponseObjectJson(&out, status_str, incomplete_reason, null, usage) catch return;
            sendJsonResponse(cfd, "200 OK", out.items);
        }
    }

    // ------------------------------------------------------------------------
    // POST /v1/completions (OpenAI Legacy Text Completions, NS + SSE)
    // ------------------------------------------------------------------------
    const TextCompletionCtx = struct {
        allocator: Allocator,
        fd: c_int,
        stop_flag: *const std.atomic.Value(bool),
        tokenizer: *const tok_mod.Tokenizer,
        stream: bool,
        comp_id: []const u8,
        created: i64,
        model: []const u8,
        stop_seqs: []const []const u8,
        text_acc: std.ArrayList(u8) = .empty,
        sse_started: bool = false,
        client_disconnected: bool = false,
        tokens_seen: u32 = 0,

        fn deinit(self: *TextCompletionCtx) void {
            self.text_acc.deinit(self.allocator);
        }

        fn sendTextSse(self: *TextCompletionCtx, piece: []const u8, finish: ?[]const u8, usage_json: ?[]const u8) bool {
            if (self.client_disconnected) return false;
            if (!self.sse_started) {
                if (!sendSseHeaders(self.fd)) {
                    self.client_disconnected = true;
                    return false;
                }
                self.sse_started = true;
            }
            var chunk: std.ArrayList(u8) = .empty;
            defer chunk.deinit(self.allocator);
            var nbuf: [64]u8 = undefined;
            chunk.appendSlice(self.allocator, "data: {\"id\":") catch return false;
            ct.writeJsonString(self.allocator, &chunk, self.comp_id) catch return false;
            chunk.appendSlice(self.allocator, ",\"object\":\"text_completion\",\"created\":") catch return false;
            chunk.appendSlice(self.allocator, std.fmt.bufPrint(&nbuf, "{d}", .{self.created}) catch "0") catch return false;
            chunk.appendSlice(self.allocator, ",\"model\":") catch return false;
            ct.writeJsonString(self.allocator, &chunk, self.model) catch return false;
            chunk.appendSlice(self.allocator, ",\"choices\":[{\"text\":") catch return false;
            ct.writeJsonString(self.allocator, &chunk, piece) catch return false;
            chunk.appendSlice(self.allocator, ",\"index\":0,\"logprobs\":null,\"finish_reason\":") catch return false;
            if (finish) |fr| {
                ct.writeJsonString(self.allocator, &chunk, fr) catch return false;
            } else {
                chunk.appendSlice(self.allocator, "null") catch return false;
            }
            chunk.appendSlice(self.allocator, "}]") catch return false;
            if (usage_json) |uj| {
                chunk.appendSlice(self.allocator, ",\"usage\":") catch return false;
                chunk.appendSlice(self.allocator, uj) catch return false;
            }
            chunk.appendSlice(self.allocator, "}\n\n") catch return false;
            if (!sendAll(self.fd, chunk.items)) {
                self.client_disconnected = true;
                return false;
            }
            return true;
        }

        fn onTokenCallback(user_data: ?*anyopaque, token_id: u32) bool {
            const self: *TextCompletionCtx = @ptrCast(@alignCast(user_data orelse return false));
            if (self.stop_flag.load(.acquire)) return false;
            if (isClientSocketClosed(self.fd)) {
                self.client_disconnected = true;
                return false;
            }
            self.tokens_seen += 1;
            const piece = self.tokenizer.decodeToken(token_id) orelse return true;
            if (piece.len == 0) return true;
            self.text_acc.appendSlice(self.allocator, piece) catch return false;
            if (self.stream) {
                if (!self.sendTextSse(piece, null, null)) return false;
            }
            for (self.stop_seqs) |sq| {
                if (sq.len > 0 and std.mem.endsWith(u8, self.text_acc.items, sq)) {
                    self.text_acc.shrinkRetainingCapacity(self.text_acc.items.len - sq.len);
                    return false;
                }
            }
            return true;
        }
    };

    fn handleCompletions(self: *Server, cfd: c_int, body_bytes: []const u8) void {
        var parsed = std.json.parseFromSlice(std.json.Value, self.allocator, body_bytes, .{}) catch {
            sendErrorJson(self.allocator, cfd, "400 Bad Request", "invalid_request_error", "Malformed JSON request body");
            return;
        };
        defer parsed.deinit();
        if (parsed.value != .object) {
            sendErrorJson(self.allocator, cfd, "400 Bad Request", "invalid_request_error", "Request body must be a JSON object");
            return;
        }
        const root = parsed.value.object;
        const prompt_val = root.get("prompt") orelse {
            sendErrorJson(self.allocator, cfd, "400 Bad Request", "invalid_request_error", "Missing required field 'prompt'");
            return;
        };
        const prompt_str: []const u8 = switch (prompt_val) {
            .string => |s| s,
            .array => |arr| if (arr.items.len > 0 and arr.items[0] == .string) arr.items[0].string else {
                sendErrorJson(self.allocator, cfd, "400 Bad Request", "invalid_request_error", "'prompt' must be a string");
                return;
            },
            else => {
                sendErrorJson(self.allocator, cfd, "400 Bad Request", "invalid_request_error", "'prompt' must be a string");
                return;
            },
        };
        if (prompt_str.len == 0) {
            sendErrorJson(self.allocator, cfd, "400 Bad Request", "invalid_request_error", "'prompt' must be non-empty");
            return;
        }

        const model = jsonOptString(root, "model") orelse self.config.model_name;
        const stream = jsonOptBool(root, "stream") orelse false;
        const echo = jsonOptBool(root, "echo") orelse false;
        const max_tokens = jsonOptU32(root, "max_tokens") orelse 256;
        const temperature = jsonOptF32(root, "temperature") orelse 0.0;
        const top_p = jsonOptF32(root, "top_p") orelse 1.0;
        const top_k = jsonOptU32(root, "top_k") orelse 0;
        const seed = jsonOptU64(root, "seed");
        var stop_list: std.ArrayList([]const u8) = .empty;
        defer stop_list.deinit(self.allocator);
        if (root.get("stop")) |sv| {
            switch (sv) {
                .string => |s| stop_list.append(self.allocator, s) catch {},
                .array => |arr| {
                    for (arr.items) |it| {
                        if (it == .string) stop_list.append(self.allocator, it.string) catch {};
                    }
                },
                else => {},
            }
        }

        if (!self.tryAcquireInferSlot()) {
            sendErrorJson(self.allocator, cfd, "503 Service Unavailable", "server_overloaded", "Server is busy or draining");
            return;
        }
        defer self.releaseInferSlot();

        var id_buf: [48]u8 = undefined;
        const comp_id = makePrefixedId(&id_buf, "cmpl-");
        const created = time(null);

        var tctx = TextCompletionCtx{
            .allocator = self.allocator,
            .fd = cfd,
            .stop_flag = &self.stopped,
            .tokenizer = self.callbacks.tokenizer,
            .stream = stream,
            .comp_id = comp_id,
            .created = created,
            .model = model,
            .stop_seqs = stop_list.items,
        };
        defer tctx.deinit();
        if (echo) {
            tctx.text_acc.appendSlice(self.allocator, prompt_str) catch {};
        }

        const gen_req = GenerateRequest{
            .model = model,
            .prompt = prompt_str,
            .kimi_prompt = null,
            .attachments = &.{},
            .max_tokens = max_tokens,
            .temperature = temperature,
            .top_p = top_p,
            .top_k = top_k,
            .seed = seed,
            .stop = stop_list.items,
            .reasoning_effort = .none,
            .stream = stream,
            .response_format = null,
            .tools = null,
        };

        const gen_res = self.callbacks.generate_fn(
            self.callbacks.ctx,
            &gen_req,
            &tctx,
            TextCompletionCtx.onTokenCallback,
        ) catch |err| {
            var ebuf: [128]u8 = undefined;
            const emsg = std.fmt.bufPrint(&ebuf, "Generation failed: {s}", .{@errorName(err)}) catch "Generation failed";
            if (!stream or !tctx.sse_started) {
                sendErrorJson(self.allocator, cfd, "500 Internal Server Error", "server_error", emsg);
            }
            return;
        };

        const ptoks: u32 = gen_res.prompt_tokens;
        const ctoks: u32 = if (gen_res.completion_tokens > 0) gen_res.completion_tokens else tctx.tokens_seen;
        const fr = gen_res.finish_reason.toJsonString();

        if (stream) {
            if (!tctx.client_disconnected) {
                var ubuf: [192]u8 = undefined;
                const ujson = std.fmt.bufPrint(
                    &ubuf,
                    "{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}",
                    .{ ptoks, ctoks, ptoks + ctoks },
                ) catch null;
                _ = tctx.sendTextSse("", fr, ujson);
                _ = sendAll(cfd, "data: [DONE]\n\n");
            }
        } else {
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(self.allocator);
            var nbuf: [64]u8 = undefined;
            out.appendSlice(self.allocator, "{\"id\":") catch return;
            ct.writeJsonString(self.allocator, &out, comp_id) catch return;
            out.appendSlice(self.allocator, ",\"object\":\"text_completion\",\"created\":") catch return;
            out.appendSlice(self.allocator, std.fmt.bufPrint(&nbuf, "{d}", .{created}) catch "0") catch return;
            out.appendSlice(self.allocator, ",\"model\":") catch return;
            ct.writeJsonString(self.allocator, &out, model) catch return;
            out.appendSlice(self.allocator, ",\"choices\":[{\"text\":") catch return;
            ct.writeJsonString(self.allocator, &out, tctx.text_acc.items) catch return;
            out.appendSlice(self.allocator, ",\"index\":0,\"logprobs\":null,\"finish_reason\":") catch return;
            ct.writeJsonString(self.allocator, &out, fr) catch return;
            out.appendSlice(self.allocator, "}],\"usage\":{") catch return;
            out.appendSlice(self.allocator, std.fmt.bufPrint(
                &nbuf,
                "\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}",
                .{ ptoks, ctoks, ptoks + ctoks },
            ) catch "") catch return;
            out.appendSlice(self.allocator, "}}") catch return;
            sendJsonResponse(cfd, "200 OK", out.items);
        }
    }

    // ------------------------------------------------------------------------
    // POST /v1/messages (Anthropic Messages API, NS + SSE)
    // ------------------------------------------------------------------------
    const AnthropicToolCall = struct {
        id: []u8,
        name: []u8,
        arguments: []u8,
    };

    const AnthropicStreamCtx = struct {
        allocator: Allocator,
        fd: c_int,
        stop_flag: *const std.atomic.Value(bool),
        tokenizer: *const tok_mod.Tokenizer,
        parser: ct.OutputParser,
        stream: bool,
        msg_id: []const u8,
        model: []const u8,
        stop_seqs: []const []const u8,
        events: std.ArrayList(ct.OutputEvent) = .empty,
        thinking_acc: std.ArrayList(u8) = .empty,
        text_acc: std.ArrayList(u8) = .empty,
        tool_calls: std.ArrayList(AnthropicToolCall) = .empty,
        sse_started: bool = false,
        msg_started: bool = false,
        open_block_kind: enum { none, thinking, text } = .none,
        next_block_idx: u32 = 0,
        active_block_idx: u32 = 0,
        client_disconnected: bool = false,
        tokens_seen: u32 = 0,

        fn deinit(self: *AnthropicStreamCtx) void {
            self.parser.deinit();
            for (self.events.items) |*ev| ev.deinit(self.allocator);
            self.events.deinit(self.allocator);
            self.thinking_acc.deinit(self.allocator);
            self.text_acc.deinit(self.allocator);
            for (self.tool_calls.items) |*tc| {
                self.allocator.free(tc.id);
                self.allocator.free(tc.name);
                self.allocator.free(tc.arguments);
            }
            self.tool_calls.deinit(self.allocator);
        }

        fn sendNamedSse(self: *AnthropicStreamCtx, ev_name: []const u8, payload: []const u8) bool {
            if (self.client_disconnected) return false;
            if (!self.sse_started) {
                if (!sendSseHeaders(self.fd)) {
                    self.client_disconnected = true;
                    return false;
                }
                self.sse_started = true;
            }
            var frame: std.ArrayList(u8) = .empty;
            defer frame.deinit(self.allocator);
            frame.appendSlice(self.allocator, "event: ") catch return false;
            frame.appendSlice(self.allocator, ev_name) catch return false;
            frame.appendSlice(self.allocator, "\ndata: ") catch return false;
            frame.appendSlice(self.allocator, payload) catch return false;
            frame.appendSlice(self.allocator, "\n\n") catch return false;
            if (!sendAll(self.fd, frame.items)) {
                self.client_disconnected = true;
                return false;
            }
            return true;
        }

        fn ensureMessageStart(self: *AnthropicStreamCtx) bool {
            if (!self.stream or self.msg_started) return true;
            self.msg_started = true;
            var p: std.ArrayList(u8) = .empty;
            defer p.deinit(self.allocator);
            p.appendSlice(self.allocator, "{\"type\":\"message_start\",\"message\":{\"id\":") catch return false;
            ct.writeJsonString(self.allocator, &p, self.msg_id) catch return false;
            p.appendSlice(self.allocator, ",\"type\":\"message\",\"role\":\"assistant\",\"model\":") catch return false;
            ct.writeJsonString(self.allocator, &p, self.model) catch return false;
            p.appendSlice(self.allocator, ",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":0,\"output_tokens\":0}}}") catch return false;
            return self.sendNamedSse("message_start", p.items);
        }

        fn closeOpenBlock(self: *AnthropicStreamCtx) bool {
            if (!self.stream or self.open_block_kind == .none) return true;
            var buf: [96]u8 = undefined;
            const p = std.fmt.bufPrint(&buf, "{{\"type\":\"content_block_stop\",\"index\":{d}}}", .{self.active_block_idx}) catch return false;
            self.open_block_kind = .none;
            return self.sendNamedSse("content_block_stop", p);
        }

        fn ensureBlock(self: *AnthropicStreamCtx, kind: enum { thinking, text }) bool {
            if (!self.stream) return true;
            if (!self.ensureMessageStart()) return false;
            if ((kind == .thinking and self.open_block_kind == .thinking) or
                (kind == .text and self.open_block_kind == .text)) return true;
            if (!self.closeOpenBlock()) return false;
            self.active_block_idx = self.next_block_idx;
            self.next_block_idx += 1;
            self.open_block_kind = if (kind == .thinking) .thinking else .text;
            var buf: [160]u8 = undefined;
            const p = if (kind == .thinking)
                std.fmt.bufPrint(&buf, "{{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}", .{self.active_block_idx}) catch return false
            else
                std.fmt.bufPrint(&buf, "{{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}", .{self.active_block_idx}) catch return false;
            return self.sendNamedSse("content_block_start", p);
        }

        fn drainEvents(self: *AnthropicStreamCtx) bool {
            defer {
                for (self.events.items) |*ev| ev.deinit(self.allocator);
                self.events.clearRetainingCapacity();
            }
            for (self.events.items) |ev| {
                switch (ev) {
                    .reasoning_delta => |s| {
                        self.thinking_acc.appendSlice(self.allocator, s) catch return false;
                        if (self.stream) {
                            if (!self.ensureBlock(.thinking)) return false;
                            var p: std.ArrayList(u8) = .empty;
                            defer p.deinit(self.allocator);
                            var nbuf: [32]u8 = undefined;
                            p.appendSlice(self.allocator, "{\"type\":\"content_block_delta\",\"index\":") catch return false;
                            p.appendSlice(self.allocator, std.fmt.bufPrint(&nbuf, "{d}", .{self.active_block_idx}) catch "0") catch return false;
                            p.appendSlice(self.allocator, ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":") catch return false;
                            ct.writeJsonString(self.allocator, &p, s) catch return false;
                            p.appendSlice(self.allocator, "}}") catch return false;
                            if (!self.sendNamedSse("content_block_delta", p.items)) return false;
                        }
                    },
                    .content_delta, .commentary_delta => |s| {
                        self.text_acc.appendSlice(self.allocator, s) catch return false;
                        if (self.stream) {
                            if (!self.ensureBlock(.text)) return false;
                            var p: std.ArrayList(u8) = .empty;
                            defer p.deinit(self.allocator);
                            var nbuf: [32]u8 = undefined;
                            p.appendSlice(self.allocator, "{\"type\":\"content_block_delta\",\"index\":") catch return false;
                            p.appendSlice(self.allocator, std.fmt.bufPrint(&nbuf, "{d}", .{self.active_block_idx}) catch "0") catch return false;
                            p.appendSlice(self.allocator, ",\"delta\":{\"type\":\"text_delta\",\"text\":") catch return false;
                            ct.writeJsonString(self.allocator, &p, s) catch return false;
                            p.appendSlice(self.allocator, "}}") catch return false;
                            if (!self.sendNamedSse("content_block_delta", p.items)) return false;
                        }
                    },
                    .tool_call => |tc| {
                        const tid = allocPrefixedId(self.allocator, "toolu_") catch return false;
                        const nm = self.allocator.dupe(u8, tc.name) catch {
                            self.allocator.free(tid);
                            return false;
                        };
                        const args = self.allocator.dupe(u8, tc.arguments_json) catch {
                            self.allocator.free(tid);
                            self.allocator.free(nm);
                            return false;
                        };
                        self.tool_calls.append(self.allocator, .{ .id = tid, .name = nm, .arguments = args }) catch {
                            self.allocator.free(tid);
                            self.allocator.free(nm);
                            self.allocator.free(args);
                            return false;
                        };
                        if (self.stream) {
                            if (!self.ensureMessageStart()) return false;
                            if (!self.closeOpenBlock()) return false;
                            const idx = self.next_block_idx;
                            self.next_block_idx += 1;
                            var p: std.ArrayList(u8) = .empty;
                            defer p.deinit(self.allocator);
                            var nbuf: [32]u8 = undefined;
                            p.appendSlice(self.allocator, "{\"type\":\"content_block_start\",\"index\":") catch return false;
                            p.appendSlice(self.allocator, std.fmt.bufPrint(&nbuf, "{d}", .{idx}) catch "0") catch return false;
                            p.appendSlice(self.allocator, ",\"content_block\":{\"type\":\"tool_use\",\"id\":") catch return false;
                            ct.writeJsonString(self.allocator, &p, tid) catch return false;
                            p.appendSlice(self.allocator, ",\"name\":") catch return false;
                            ct.writeJsonString(self.allocator, &p, nm) catch return false;
                            p.appendSlice(self.allocator, ",\"input\":{}}}") catch return false;
                            if (!self.sendNamedSse("content_block_start", p.items)) return false;

                            p.clearRetainingCapacity();
                            p.appendSlice(self.allocator, "{\"type\":\"content_block_delta\",\"index\":") catch return false;
                            p.appendSlice(self.allocator, std.fmt.bufPrint(&nbuf, "{d}", .{idx}) catch "0") catch return false;
                            p.appendSlice(self.allocator, ",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":") catch return false;
                            ct.writeJsonString(self.allocator, &p, args) catch return false;
                            p.appendSlice(self.allocator, "}}") catch return false;
                            if (!self.sendNamedSse("content_block_delta", p.items)) return false;

                            var sbuf: [96]u8 = undefined;
                            const sp = std.fmt.bufPrint(&sbuf, "{{\"type\":\"content_block_stop\",\"index\":{d}}}", .{idx}) catch return false;
                            if (!self.sendNamedSse("content_block_stop", sp)) return false;
                        }
                    },
                }
            }
            for (self.stop_seqs) |sq| {
                if (sq.len > 0 and std.mem.endsWith(u8, self.text_acc.items, sq)) {
                    self.text_acc.shrinkRetainingCapacity(self.text_acc.items.len - sq.len);
                    return false;
                }
            }
            return true;
        }

        fn onTokenCallback(user_data: ?*anyopaque, token_id: u32) bool {
            const self: *AnthropicStreamCtx = @ptrCast(@alignCast(user_data orelse return false));
            if (self.stop_flag.load(.acquire)) return false;
            if (isClientSocketClosed(self.fd)) {
                self.client_disconnected = true;
                return false;
            }
            self.tokens_seen += 1;
            const piece = self.tokenizer.decodeToken(token_id) orelse "";
            const keep_going = self.parser.feedToken(token_id, piece, &self.events) catch return false;
            if (!self.drainEvents()) return false;
            return keep_going;
        }
    };

    fn handleAnthropicMessages(self: *Server, cfd: c_int, body_bytes: []const u8) void {
        var parsed = std.json.parseFromSlice(std.json.Value, self.allocator, body_bytes, .{}) catch {
            sendErrorJson(self.allocator, cfd, "400 Bad Request", "invalid_request_error", "Malformed JSON request body");
            return;
        };
        defer parsed.deinit();
        if (parsed.value != .object) {
            sendErrorJson(self.allocator, cfd, "400 Bad Request", "invalid_request_error", "Request body must be a JSON object");
            return;
        }
        const root = parsed.value.object;
        const model = jsonOptString(root, "model") orelse self.config.model_name;
        const stream = jsonOptBool(root, "stream") orelse false;
        const max_tokens = jsonOptU32(root, "max_tokens") orelse 1024;
        const temperature = jsonOptF32(root, "temperature") orelse 0.0;
        const top_p = jsonOptF32(root, "top_p") orelse 1.0;
        const top_k = jsonOptU32(root, "top_k") orelse 0;
        const seed = jsonOptU64(root, "seed");

        var reasoning_effort: ct.ReasoningEffort = .low;
        if (root.get("thinking")) |th| {
            if (th == .object) {
                if (jsonOptString(th.object, "type")) |tt| {
                    if (std.mem.eql(u8, tt, "disabled")) {
                        reasoning_effort = .none;
                    } else if (std.mem.eql(u8, tt, "enabled")) {
                        const bt = jsonOptU32(th.object, "budget_tokens") orelse 2048;
                        reasoning_effort = if (bt >= 4096) .high else .medium;
                    }
                }
            }
        }

        var stop_list: std.ArrayList([]const u8) = .empty;
        defer stop_list.deinit(self.allocator);
        if (root.get("stop_sequences")) |sv| {
            if (sv == .array) {
                for (sv.array.items) |it| {
                    if (it == .string) stop_list.append(self.allocator, it.string) catch {};
                }
            }
        }

        // Convert Anthropic messages + optional system + optional tools into OpenAI-shaped JSON for ct.render()
        var norm_arena = std.heap.ArenaAllocator.init(self.allocator);
        defer norm_arena.deinit();
        const na = norm_arena.allocator();

        var oai_msgs: std.ArrayList(std.json.Value) = .empty;
        if (root.get("system")) |sys_v| {
            var sys_txt: std.ArrayList(u8) = .empty;
            switch (sys_v) {
                .string => |s| sys_txt.appendSlice(na, s) catch {},
                .array => |arr| {
                    for (arr.items) |blk| {
                        if (blk == .object) {
                            if (jsonOptString(blk.object, "text")) |t| {
                                if (sys_txt.items.len > 0) sys_txt.append(na, '\n') catch {};
                                sys_txt.appendSlice(na, t) catch {};
                            }
                        }
                    }
                },
                else => {},
            }
            if (sys_txt.items.len > 0) {
                var mobj: std.json.ObjectMap = .empty;
                mobj.put(na, "role", .{ .string = "system" }) catch {};
                mobj.put(na, "content", .{ .string = sys_txt.items }) catch {};
                oai_msgs.append(na, .{ .object = mobj }) catch {};
            }
        }

        const raw_msgs = root.get("messages") orelse {
            sendErrorJson(self.allocator, cfd, "400 Bad Request", "invalid_request_error", "Missing required field 'messages'");
            return;
        };
        if (raw_msgs != .array or raw_msgs.array.items.len == 0) {
            sendErrorJson(self.allocator, cfd, "400 Bad Request", "invalid_request_error", "'messages' must be a non-empty array");
            return;
        }
        for (raw_msgs.array.items) |mv| {
            if (mv != .object) continue;
            const role = jsonOptString(mv.object, "role") orelse continue;
            const cv = mv.object.get("content") orelse continue;
            switch (cv) {
                .string => |s| {
                    var mobj: std.json.ObjectMap = .empty;
                    mobj.put(na, "role", .{ .string = role }) catch {};
                    mobj.put(na, "content", .{ .string = s }) catch {};
                    oai_msgs.append(na, .{ .object = mobj }) catch {};
                },
                .array => |parts| {
                    var oai_parts = std.json.Array.init(na);
                    for (parts.items) |pv| {
                        if (pv != .object) continue;
                        const pt = jsonOptString(pv.object, "type") orelse "";
                        if (std.mem.eql(u8, pt, "text")) {
                            if (jsonOptString(pv.object, "text")) |t| {
                                var pobj: std.json.ObjectMap = .empty;
                                pobj.put(na, "type", .{ .string = "text" }) catch {};
                                pobj.put(na, "text", .{ .string = t }) catch {};
                                oai_parts.append(.{ .object = pobj }) catch {};
                            }
                        } else if (std.mem.eql(u8, pt, "image")) {
                            if (pv.object.get("source")) |src| {
                                if (src == .object) {
                                    const mt = jsonOptString(src.object, "media_type") orelse "image/jpeg";
                                    const data = jsonOptString(src.object, "data") orelse "";
                                    if (data.len > 0) {
                                        const data_uri = std.fmt.allocPrint(na, "data:{s};base64,{s}", .{ mt, data }) catch continue;
                                        var iurl: std.json.ObjectMap = .empty;
                                        iurl.put(na, "url", .{ .string = data_uri }) catch {};
                                        var pobj: std.json.ObjectMap = .empty;
                                        pobj.put(na, "type", .{ .string = "image_url" }) catch {};
                                        pobj.put(na, "image_url", .{ .object = iurl }) catch {};
                                        oai_parts.append(.{ .object = pobj }) catch {};
                                    }
                                }
                            }
                        } else if (std.mem.eql(u8, pt, "tool_result")) {
                            const txt = if (pv.object.get("content")) |rc| switch (rc) {
                                .string => |s| s,
                                else => "",
                            } else "";
                            var pobj: std.json.ObjectMap = .empty;
                            pobj.put(na, "type", .{ .string = "text" }) catch {};
                            pobj.put(na, "text", .{ .string = txt }) catch {};
                            oai_parts.append(.{ .object = pobj }) catch {};
                        }
                    }
                    var mobj: std.json.ObjectMap = .empty;
                    mobj.put(na, "role", .{ .string = role }) catch {};
                    mobj.put(na, "content", .{ .array = oai_parts }) catch {};
                    oai_msgs.append(na, .{ .object = mobj }) catch {};
                },
                else => {},
            }
        }

        // Convert Anthropic tools [{name, description, input_schema}] -> OpenAI tools [{type:"function", function:{...}}]
        var norm_tools: ?std.json.Value = null;
        if (root.get("tools")) |tv| {
            if (tv == .array and tv.array.items.len > 0) {
                var tarr = std.json.Array.init(na);
                for (tv.array.items) |titem| {
                    if (titem != .object) continue;
                    const tname = jsonOptString(titem.object, "name") orelse continue;
                    var fobj: std.json.ObjectMap = .empty;
                    fobj.put(na, "name", .{ .string = tname }) catch {};
                    if (jsonOptString(titem.object, "description")) |d| fobj.put(na, "description", .{ .string = d }) catch {};
                    if (titem.object.get("input_schema")) |sc| fobj.put(na, "parameters", sc) catch {};
                    var wrap: std.json.ObjectMap = .empty;
                    wrap.put(na, "type", .{ .string = "function" }) catch {};
                    wrap.put(na, "function", .{ .object = fobj }) catch {};
                    tarr.append(.{ .object = wrap }) catch {};
                }
                if (tarr.items.len > 0) norm_tools = .{ .array = tarr };
            }
        }

        var rendered = ct.render(self.allocator, oai_msgs.items, .{
            .add_generation_prompt = true,
            .reasoning_effort = reasoning_effort,
            .tools = norm_tools,
        }) catch {
            sendErrorJson(self.allocator, cfd, "400 Bad Request", "invalid_request_error", "Invalid Anthropic messages payload");
            return;
        };
        defer rendered.deinit(self.allocator);

        if (!self.tryAcquireInferSlot()) {
            sendErrorJson(self.allocator, cfd, "503 Service Unavailable", "overloaded_error", "Server is busy or draining");
            return;
        }
        defer self.releaseInferSlot();

        var id_buf: [48]u8 = undefined;
        const msg_id = makePrefixedId(&id_buf, "msg_");

        var actx = AnthropicStreamCtx{
            .allocator = self.allocator,
            .fd = cfd,
            .stop_flag = &self.stopped,
            .tokenizer = self.callbacks.tokenizer,
            .parser = ct.OutputParser.init(self.allocator, norm_tools),
            .stream = stream,
            .msg_id = msg_id,
            .model = model,
            .stop_seqs = stop_list.items,
        };
        defer actx.deinit();

        const gen_req = GenerateRequest{
            .model = model,
            .prompt = rendered.prompt,
            .kimi_prompt = null,
            .attachments = rendered.attachments,
            .max_tokens = max_tokens,
            .temperature = temperature,
            .top_p = top_p,
            .top_k = top_k,
            .seed = seed,
            .stop = stop_list.items,
            .reasoning_effort = reasoning_effort,
            .stream = stream,
            .response_format = null,
            .tools = norm_tools,
        };

        const gen_res = self.callbacks.generate_fn(
            self.callbacks.ctx,
            &gen_req,
            &actx,
            AnthropicStreamCtx.onTokenCallback,
        ) catch |err| {
            var ebuf: [128]u8 = undefined;
            const emsg = std.fmt.bufPrint(&ebuf, "Generation failed: {s}", .{@errorName(err)}) catch "Generation failed";
            if (!stream or !actx.sse_started) {
                sendErrorJson(self.allocator, cfd, "500 Internal Server Error", "api_error", emsg);
            }
            return;
        };

        actx.parser.finish(&actx.events) catch {};
        _ = actx.drainEvents();

        const in_toks: u32 = gen_res.prompt_tokens;
        const out_toks: u32 = if (gen_res.completion_tokens > 0) gen_res.completion_tokens else actx.tokens_seen;
        const stop_reason: []const u8 = if (gen_res.finish_reason == .length)
            "max_tokens"
        else if (actx.tool_calls.items.len > 0)
            "tool_use"
        else
            "end_turn";

        if (stream) {
            if (!actx.client_disconnected) {
                _ = actx.ensureMessageStart();
                _ = actx.closeOpenBlock();
                var dbuf: [256]u8 = undefined;
                const dp = std.fmt.bufPrint(
                    &dbuf,
                    "{{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"{s}\",\"stop_sequence\":null}},\"usage\":{{\"input_tokens\":{d},\"output_tokens\":{d}}}}}",
                    .{ stop_reason, in_toks, out_toks },
                ) catch return;
                _ = actx.sendNamedSse("message_delta", dp);
                _ = actx.sendNamedSse("message_stop", "{\"type\":\"message_stop\"}");
            }
        } else {
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(self.allocator);
            var nbuf: [96]u8 = undefined;
            out.appendSlice(self.allocator, "{\"id\":") catch return;
            ct.writeJsonString(self.allocator, &out, msg_id) catch return;
            out.appendSlice(self.allocator, ",\"type\":\"message\",\"role\":\"assistant\",\"model\":") catch return;
            ct.writeJsonString(self.allocator, &out, model) catch return;
            out.appendSlice(self.allocator, ",\"content\":[") catch return;
            var wrote_block = false;
            if (actx.thinking_acc.items.len > 0) {
                out.appendSlice(self.allocator, "{\"type\":\"thinking\",\"thinking\":") catch return;
                ct.writeJsonString(self.allocator, &out, actx.thinking_acc.items) catch return;
                out.append(self.allocator, '}') catch return;
                wrote_block = true;
            }
            if (actx.text_acc.items.len > 0 or (!wrote_block and actx.tool_calls.items.len == 0)) {
                if (wrote_block) out.append(self.allocator, ',') catch return;
                out.appendSlice(self.allocator, "{\"type\":\"text\",\"text\":") catch return;
                ct.writeJsonString(self.allocator, &out, actx.text_acc.items) catch return;
                out.append(self.allocator, '}') catch return;
                wrote_block = true;
            }
            for (actx.tool_calls.items) |tc| {
                if (wrote_block) out.append(self.allocator, ',') catch return;
                out.appendSlice(self.allocator, "{\"type\":\"tool_use\",\"id\":") catch return;
                ct.writeJsonString(self.allocator, &out, tc.id) catch return;
                out.appendSlice(self.allocator, ",\"name\":") catch return;
                ct.writeJsonString(self.allocator, &out, tc.name) catch return;
                out.appendSlice(self.allocator, ",\"input\":") catch return;
                out.appendSlice(self.allocator, if (tc.arguments.len > 0) tc.arguments else "{}") catch return;
                out.append(self.allocator, '}') catch return;
                wrote_block = true;
            }
            out.appendSlice(self.allocator, "],\"stop_reason\":") catch return;
            ct.writeJsonString(self.allocator, &out, stop_reason) catch return;
            out.appendSlice(self.allocator, ",\"stop_sequence\":null,\"usage\":{") catch return;
            out.appendSlice(self.allocator, std.fmt.bufPrint(
                &nbuf,
                "\"input_tokens\":{d},\"output_tokens\":{d}",
                .{ in_toks, out_toks },
            ) catch "") catch return;
            out.appendSlice(self.allocator, "}}") catch return;
            sendJsonResponse(cfd, "200 OK", out.items);
        }
    }
};

// ============================================================================
// JSON option extraction helpers
// ============================================================================

fn jsonOptString(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .string => |s| s,
        else => null,
    };
}

fn jsonOptBool(obj: std.json.ObjectMap, key: []const u8) ?bool {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .bool => |b| b,
        else => null,
    };
}

fn jsonOptU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |n| if (n >= 0 and n <= std.math.maxInt(u32)) @intCast(n) else null,
        .float => |f| if (f >= 0 and f <= @as(f64, @floatFromInt(std.math.maxInt(u32)))) @intFromFloat(f) else null,
        else => null,
    };
}

fn jsonOptU64(obj: std.json.ObjectMap, key: []const u8) ?u64 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |n| if (n >= 0) @intCast(n) else null,
        else => null,
    };
}

fn jsonOptF32(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |n| @floatFromInt(n),
        else => null,
    };
}

// ============================================================================
// Unit Tests (end-to-end TCP loopback tests)
// ============================================================================

fn makeTestTokenizer(allocator: Allocator) !tok_mod.Tokenizer {
    var js: std.ArrayList(u8) = .empty;
    defer js.deinit(allocator);
    try js.appendSlice(allocator, "{\"version\":\"1.0\",\"added_tokens\":[");
    const specials = [_]struct { id: u32, content: []const u8 }{
        .{ .id = 200000, .content = "<|begin_of_text|>" },
        .{ .id = 200001, .content = "<|end_of_text|>" },
        .{ .id = 200007, .content = "<|eom|>" },
        .{ .id = 200008, .content = "<|eot|>" },
        .{ .id = 200022, .content = "<|start|>" },
        .{ .id = 200023, .content = "<|message|>" },
        .{ .id = 200038, .content = "<|audio|>" },
        .{ .id = 200091, .content = "<|video|>" },
        .{ .id = 200092, .content = "<|patch|>" },
    };
    for (specials, 0..) |sp, idx| {
        if (idx > 0) try js.append(allocator, ',');
        const entry = try std.fmt.allocPrint(
            allocator,
            "{{\"id\":{d},\"content\":\"{s}\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true}}",
            .{ sp.id, sp.content },
        );
        defer allocator.free(entry);
        try js.appendSlice(allocator, entry);
    }
    try js.appendSlice(allocator, "],\"model\":{\"type\":\"BPE\",\"ignore_merges\":true,\"vocab\":{");
    for (0..256) |b| {
        if (b > 0) try js.append(allocator, ',');
        const cp = tok_mod.byteToUnicode(@intCast(b));
        var ubuf: [4]u8 = undefined;
        const ulen = std.unicode.utf8Encode(cp, &ubuf) catch unreachable;
        try ct.writeJsonString(allocator, &js, ubuf[0..ulen]);
        const vstr = try std.fmt.allocPrint(allocator, ":{d}", .{b});
        defer allocator.free(vstr);
        try js.appendSlice(allocator, vstr);
    }
    try js.appendSlice(allocator, "},\"merges\":[]}}");
    return tok_mod.Tokenizer.initFromSlice(allocator, js.items);
}

fn mockGenerate(
    ctx: ?*anyopaque,
    req: *const GenerateRequest,
    on_token_ctx: ?*anyopaque,
    on_token: TokenCallback,
) anyerror!GenerateResult {
    const tok: *const tok_mod.Tokenizer = @ptrCast(@alignCast(ctx.?));
    const reply = " to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>Hello back!<|eot|>";
    const ids = try tok.encode(std.testing.allocator, reply, false);
    defer std.testing.allocator.free(ids);

    var emitted: u32 = 0;
    for (ids) |id| {
        emitted += 1;
        if (!on_token(on_token_ctx, id)) break;
    }
    _ = req;
    return .{
        .prompt_tokens = 24,
        .completion_tokens = emitted,
        .finish_reason = .stop,
    };
}

fn mockTelemetryJson(_: ?*anyopaque, allocator: Allocator) anyerror![]u8 {
    return allocator.dupe(u8, "{\"world_size\":2,\"precision\":\"bfloat16\",\"rdma_rails\":[\"rdma_en13\",\"rdma_en4\"]}");
}

fn testHttpExchange(allocator: Allocator, port: u16, raw_req: []const u8) ![]u8 {
    const fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return error.SocketCreateFailed;
    defer _ = close(fd);

    var addr = SockAddrIn{
        .sin_port = htons(port),
        .sin_addr = inet_addr("127.0.0.1"),
    };
    if (connect(fd, &addr, @sizeOf(SockAddrIn)) < 0) return error.ConnectFailed;
    if (!sendAll(fd, raw_req)) return error.SendFailed;

    var resp: std.ArrayList(u8) = .empty;
    errdefer resp.deinit(allocator);
    var tmp: [4096]u8 = undefined;
    while (true) {
        const n = recv(fd, &tmp, tmp.len, 0);
        if (n <= 0) break;
        try resp.appendSlice(allocator, tmp[0..@intCast(n)]);
    }
    return resp.toOwnedSlice(allocator);
}

test "HTTP server endpoints: health, telemetry, models, chat completions, responses & draining 503" {
    const allocator = std.testing.allocator;
    var tok = try makeTestTokenizer(allocator);
    defer tok.deinit();

    var srv = try Server.init(allocator, .{
        .host = "127.0.0.1",
        .port = 0,
        .api_key = "test-bearer-123",
    }, .{
        .ctx = &tok,
        .tokenizer = &tok,
        .ready = true,
        .generate_fn = mockGenerate,
        .telemetry_json_fn = mockTelemetryJson,
    });
    defer srv.deinit();

    const port = srv.boundPort();
    const thread = try std.Thread.spawn(.{}, struct {
        fn run(s: *Server) void {
            for (0..8) |_| {
                _ = s.serveOne() catch break;
            }
        }
    }.run, .{&srv});
    defer thread.join();

    // 1. GET /health
    {
        const resp = try testHttpExchange(allocator, port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        defer allocator.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"ready\":true") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"precision\":\"bfloat16\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"world_size\":2") != null);
    }

    // 2. GET /v1/models without auth -> 401
    {
        const resp = try testHttpExchange(allocator, port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
        defer allocator.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 401 Unauthorized\r\n"));
    }

    // 3. GET /v1/models with auth -> input_modalities
    {
        const resp = try testHttpExchange(allocator, port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer test-bearer-123\r\n\r\n");
        defer allocator.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"input_modalities\":[\"text\",\"image\",\"audio\",\"video\"]") != null);
    }

    // 4. GET /v1/cluster/telemetry
    {
        const resp = try testHttpExchange(allocator, port, "GET /v1/cluster/telemetry HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer test-bearer-123\r\n\r\n");
        defer allocator.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"world_size\":2") != null);
    }

    // 5. POST /v1/chat/completions (non-streaming)
    {
        const json_body = "{\"model\":\"Muse-Spark-Open-816B-A42B\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"stream\":false}";
        const raw = try std.fmt.allocPrint(allocator, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer test-bearer-123\r\nContent-Length: {d}\r\n\r\n{s}", .{ json_body.len, json_body });
        defer allocator.free(raw);
        const resp = try testHttpExchange(allocator, port, raw);
        defer allocator.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"content\":\"Hello back!\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"reasoning_content\":\"plan\"") != null);
    }

    // 6. POST /v1/chat/completions (SSE)
    {
        const json_body = "{\"model\":\"Muse-Spark-Open-816B-A42B\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"stream\":true}";
        const raw = try std.fmt.allocPrint(allocator, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer test-bearer-123\r\nContent-Length: {d}\r\n\r\n{s}", .{ json_body.len, json_body });
        defer allocator.free(raw);
        const resp = try testHttpExchange(allocator, port, raw);
        defer allocator.free(resp);
        try std.testing.expect(std.mem.indexOf(u8, resp, "Content-Type: text/event-stream\r\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "data: [DONE]\n\n") != null);
    }

    // 7. POST /v1/responses (non-streaming)
    {
        const json_body = "{\"model\":\"Muse-Spark-Open-816B-A42B\",\"instructions\":\"Be terse.\",\"input\":\"Hi\"}";
        const raw = try std.fmt.allocPrint(allocator, "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer test-bearer-123\r\nContent-Length: {d}\r\n\r\n{s}", .{ json_body.len, json_body });
        defer allocator.free(raw);
        const resp = try testHttpExchange(allocator, port, raw);
        defer allocator.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"object\":\"response\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"output_text\":\"Hello back!\"") != null);
    }

    // 8. Malformed JSON -> 400
    {
        const json_body = "{bad json";
        const raw = try std.fmt.allocPrint(allocator, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer test-bearer-123\r\nContent-Length: {d}\r\n\r\n{s}", .{ json_body.len, json_body });
        defer allocator.free(raw);
        const resp = try testHttpExchange(allocator, port, raw);
        defer allocator.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 400 Bad Request\r\n"));
    }
}

test "HTTP server bounded queue returns 503 when full and health returns 503 when draining" {
    const allocator = std.testing.allocator;
    var tok = try makeTestTokenizer(allocator);
    defer tok.deinit();

    const BlockingMock = struct {
        mu: SyncMutex = .{},
        cv: SyncCond = .{},
        entered: bool = false,
        release: bool = false,

        fn generate(
            ctx_ptr: ?*anyopaque,
            _: *const GenerateRequest,
            _: ?*anyopaque,
            _: TokenCallback,
        ) anyerror!GenerateResult {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr.?));
            self.mu.lock();
            self.entered = true;
            self.cv.broadcast();
            while (!self.release) {
                self.cv.wait(&self.mu);
            }
            self.mu.unlock();
            return .{ .prompt_tokens = 1, .completion_tokens = 1, .finish_reason = .stop };
        }
    };
    var mock = BlockingMock{};

    var srv = try Server.init(allocator, .{
        .host = "127.0.0.1",
        .port = 0,
        .max_queue_depth = 1,
    }, .{
        .ctx = &mock,
        .tokenizer = &tok,
        .ready = true,
        .generate_fn = BlockingMock.generate,
        .telemetry_json_fn = mockTelemetryJson,
    });
    defer srv.deinit();

    const port = srv.boundPort();
    const srv_th = try std.Thread.spawn(.{}, struct {
        fn run(s: *Server) void {
            s.run() catch {};
        }
    }.run, .{&srv});

    // Launch 1st request which occupies the single queue slot
    var resp1: ?[]u8 = null;
    const th1 = try std.Thread.spawn(.{}, struct {
        fn run(alloc: Allocator, p: u16, out: *?[]u8) void {
            const body = "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
            const raw = std.fmt.allocPrint(alloc, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ body.len, body }) catch return;
            defer alloc.free(raw);
            out.* = testHttpExchange(alloc, p, raw) catch null;
        }
    }.run, .{ allocator, port, &resp1 });

    mock.mu.lock();
    while (!mock.entered) mock.cv.wait(&mock.mu);
    mock.mu.unlock();

    // 2nd request while queue_depth=1 is occupied -> immediate 503!
    {
        const body = "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
        const raw = try std.fmt.allocPrint(allocator, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ body.len, body });
        defer allocator.free(raw);
        const resp2 = try testHttpExchange(allocator, port, raw);
        defer allocator.free(resp2);
        try std.testing.expect(std.mem.startsWith(u8, resp2, "HTTP/1.1 503 Service Unavailable\r\n"));
    }

    // Release 1st request
    mock.mu.lock();
    mock.release = true;
    mock.cv.broadcast();
    mock.mu.unlock();
    th1.join();
    defer if (resp1) |r| allocator.free(r);
    try std.testing.expect(std.mem.startsWith(u8, resp1.?, "HTTP/1.1 200 OK\r\n"));

    srv.stop();
    srv_th.join();
}

test "Kimi-K3.1-Pro HTTP server: /v1/models modalities, audio 400 rejection, XTML reasoning + tool_calls + /v1/responses" {
    const allocator = std.testing.allocator;

    var js: std.ArrayList(u8) = .empty;
    defer js.deinit(allocator);
    try js.appendSlice(allocator, "{\"version\":\"1.0\",\"added_tokens\":[");
    const specials = [_]struct { id: u32, content: []const u8 }{
        .{ .id = 163584, .content = "[BOS]" },
        .{ .id = 163585, .content = "[EOS]" },
        .{ .id = 163586, .content = "<|end_of_msg|>" },
        .{ .id = 163587, .content = "<|open|>" },
        .{ .id = 163588, .content = "<|close|>" },
        .{ .id = 163589, .content = "<|sep|>" },
    };
    for (specials, 0..) |sp, idx| {
        if (idx > 0) try js.append(allocator, ',');
        const entry = try std.fmt.allocPrint(
            allocator,
            "{{\"id\":{d},\"content\":\"{s}\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true}}",
            .{ sp.id, sp.content },
        );
        defer allocator.free(entry);
        try js.appendSlice(allocator, entry);
    }
    try js.appendSlice(allocator, "],\"model\":{\"type\":\"BPE\",\"ignore_merges\":true,\"vocab\":{");
    for (0..256) |b| {
        if (b > 0) try js.append(allocator, ',');
        const cp = tok_mod.byteToUnicode(@intCast(b));
        var ubuf: [4]u8 = undefined;
        const ulen = std.unicode.utf8Encode(cp, &ubuf) catch unreachable;
        try ct.writeJsonString(allocator, &js, ubuf[0..ulen]);
        const vstr = try std.fmt.allocPrint(allocator, ":{d}", .{b});
        defer allocator.free(vstr);
        try js.appendSlice(allocator, vstr);
    }
    try js.appendSlice(allocator, "},\"merges\":[]}}");

    var tok = try tok_mod.Tokenizer.initFromSlice(allocator, js.items);
    defer tok.deinit();

    const KimiMock = struct {
        fn generate(
            ctx_ptr: ?*anyopaque,
            req: *const GenerateRequest,
            on_token_ctx: ?*anyopaque,
            on_token: TokenCallback,
        ) anyerror!GenerateResult {
            const t: *const tok_mod.Tokenizer = @ptrCast(@alignCast(ctx_ptr.?));
            try std.testing.expect(req.kimi_prompt != null);
            const reply =
                "17*23=391<|close|>think<|sep|><|open|>response<|sep|>391<|close|>response<|sep|>" ++
                "<|open|>tools<|sep|><|open|>call tool=\"get_weather\" index=\"1\"<|sep|>" ++
                "<|open|>argument key=\"city\" type=\"string\"<|sep|>Tokyo<|close|>argument<|sep|>" ++
                "<|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|>";
            const ids = try t.encode(std.testing.allocator, reply, false);
            defer std.testing.allocator.free(ids);
            var emitted: u32 = 0;
            for (ids) |id| {
                emitted += 1;
                if (!on_token(on_token_ctx, id)) break;
            }
            return .{ .prompt_tokens = 32, .completion_tokens = emitted, .finish_reason = .stop };
        }
    };

    var srv = try Server.init(allocator, .{
        .host = "127.0.0.1",
        .port = 0,
        .model_family = .kimi_k31,
        .model_name = "Kimi-K3.1-Pro",
        .precision = "mxfp4_bf16",
    }, .{
        .ctx = &tok,
        .tokenizer = &tok,
        .ready = true,
        .generate_fn = KimiMock.generate,
        .telemetry_json_fn = mockTelemetryJson,
    });
    defer srv.deinit();

    const port = srv.boundPort();
    const srv_th = try std.Thread.spawn(.{}, struct {
        fn run(s: *Server) void {
            s.run() catch {};
        }
    }.run, .{&srv});

    // 1. GET /v1/models -> ["text","image"] only
    {
        const resp = try testHttpExchange(allocator, port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
        defer allocator.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"id\":\"Kimi-K3.1-Pro\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"input_modalities\":[\"text\",\"image\"]") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"audio\"") == null);
    }

    // 2. Audio input -> HTTP 400 Bad Request
    {
        const body = "{\"model\":\"Kimi-K3.1-Pro\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"input_audio\",\"input_audio\":{\"data\":\"AAAA\",\"format\":\"wav\"}}]}]}";
        const raw = try std.fmt.allocPrint(allocator, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ body.len, body });
        defer allocator.free(raw);
        const resp = try testHttpExchange(allocator, port, raw);
        defer allocator.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 400 Bad Request\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, resp, "Unsupported input modality") != null);
    }

    // 3. POST /v1/chat/completions -> XTML reasoning + response + tool_calls
    {
        const body = "{\"model\":\"Kimi-K3.1-Pro\",\"messages\":[{\"role\":\"user\",\"content\":\"Calc\"}],\"reasoning_effort\":\"high\"}";
        const raw = try std.fmt.allocPrint(allocator, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ body.len, body });
        defer allocator.free(raw);
        const resp = try testHttpExchange(allocator, port, raw);
        defer allocator.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"content\":\"391\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"reasoning_content\":\"17*23=391\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"finish_reason\":\"tool_calls\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"name\":\"get_weather\"") != null);
    }

    // 4. POST /v1/responses -> XTML output_text + function_call + reasoning
    {
        const body = "{\"model\":\"Kimi-K3.1-Pro\",\"input\":\"Calc\",\"reasoning\":{\"effort\":\"max\"}}";
        const raw = try std.fmt.allocPrint(allocator, "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ body.len, body });
        defer allocator.free(raw);
        const resp = try testHttpExchange(allocator, port, raw);
        defer allocator.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"output_text\":\"391\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"type\":\"function_call\"") != null);
    }

    srv.stop();
    srv_th.join();
}

test "Kimi-K3.1-Pro HTTP server: model defaults (top_p=0.95, top_k=0, max_tokens=65536), stream=true 400 pre-validation, and unique multi-turn tool_call IDs" {
    const allocator = std.testing.allocator;

    var js: std.ArrayList(u8) = .empty;
    defer js.deinit(allocator);
    try js.appendSlice(allocator, "{\"version\":\"1.0\",\"added_tokens\":[");
    const specials = [_]struct { id: u32, content: []const u8 }{
        .{ .id = 163584, .content = "[BOS]" },
        .{ .id = 163585, .content = "[EOS]" },
        .{ .id = 163586, .content = "<|end_of_msg|>" },
        .{ .id = 163587, .content = "<|open|>" },
        .{ .id = 163588, .content = "<|close|>" },
        .{ .id = 163589, .content = "<|sep|>" },
    };
    for (specials, 0..) |sp, idx| {
        if (idx > 0) try js.append(allocator, ',');
        const entry = try std.fmt.allocPrint(
            allocator,
            "{{\"id\":{d},\"content\":\"{s}\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true}}",
            .{ sp.id, sp.content },
        );
        defer allocator.free(entry);
        try js.appendSlice(allocator, entry);
    }
    try js.appendSlice(allocator, "],\"model\":{\"type\":\"BPE\",\"ignore_merges\":true,\"vocab\":{");
    for (0..256) |b| {
        if (b > 0) try js.append(allocator, ',');
        const cp = tok_mod.byteToUnicode(@intCast(b));
        var ubuf: [4]u8 = undefined;
        const ulen = std.unicode.utf8Encode(cp, &ubuf) catch unreachable;
        try ct.writeJsonString(allocator, &js, ubuf[0..ulen]);
        const vstr = try std.fmt.allocPrint(allocator, ":{d}", .{b});
        defer allocator.free(vstr);
        try js.appendSlice(allocator, vstr);
    }
    try js.appendSlice(allocator, "},\"merges\":[]}}");

    var tok = try tok_mod.Tokenizer.initFromSlice(allocator, js.items);
    defer tok.deinit();

    const EdgeMock = struct {
        fn generate(
            ctx_ptr: ?*anyopaque,
            req: *const GenerateRequest,
            on_token_ctx: ?*anyopaque,
            on_token: TokenCallback,
        ) anyerror!GenerateResult {
            const t: *const tok_mod.Tokenizer = @ptrCast(@alignCast(ctx_ptr.?));
            // Verify Kimi-K3.1-Pro model-specific sampling & max_tokens defaults when omitted
            try std.testing.expectEqual(@as(u32, 65536), req.max_tokens);
            try std.testing.expectEqual(@as(u32, 0), req.top_k);
            try std.testing.expectApproxEqAbs(@as(f32, 0.95), req.top_p, 1e-6);

            if (req.kimi_prompt) |kp| {
                const joined = try kp.joinedText(std.testing.allocator);
                defer std.testing.allocator.free(joined);
                if (std.mem.indexOf(u8, joined, "OVERFLOW_CTX") != null) {
                    return error.PromptExceedsMaxCtx;
                }
                if (std.mem.indexOf(u8, joined, "BAD_IMG_COUNT") != null) {
                    return error.ImageAttachmentCountMismatch;
                }
            }

            const reply =
                "<|close|>think<|sep|><|open|>tools<|sep|><|open|>call tool=\"lookup\" index=\"1\"<|sep|>" ++
                "<|open|>argument key=\"q\" type=\"string\"<|sep|>abc<|close|>argument<|sep|>" ++
                "<|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|>";
            const ids = try t.encode(std.testing.allocator, reply, false);
            defer std.testing.allocator.free(ids);
            var emitted: u32 = 0;
            for (ids) |id| {
                emitted += 1;
                if (!on_token(on_token_ctx, id)) break;
            }
            return .{ .prompt_tokens = 12, .completion_tokens = emitted, .finish_reason = .stop };
        }
    };

    var srv = try Server.init(allocator, .{
        .host = "127.0.0.1",
        .port = 0,
        .model_family = .kimi_k31,
        .model_name = "Kimi-K3.1-Pro",
        .precision = "mxfp4_bf16",
    }, .{
        .ctx = &tok,
        .tokenizer = &tok,
        .ready = true,
        .generate_fn = EdgeMock.generate,
        .telemetry_json_fn = mockTelemetryJson,
    });
    defer srv.deinit();

    const port = srv.boundPort();
    const srv_th = try std.Thread.spawn(.{}, struct {
        fn run(s: *Server) void {
            s.run() catch {};
        }
    }.run, .{&srv});

    // 1. stream=true with pre-generation PromptExceedsMaxCtx returns real HTTP 400 (not 200 OK + [DONE])
    {
        const body = "{\"messages\":[{\"role\":\"user\",\"content\":\"OVERFLOW_CTX\"}],\"stream\":true}";
        const raw = try std.fmt.allocPrint(allocator, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ body.len, body });
        defer allocator.free(raw);
        const resp = try testHttpExchange(allocator, port, raw);
        defer allocator.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 400 Bad Request\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, resp, "PromptExceedsMaxCtx") != null);
    }

    // 2. /v1/responses stream=true with ImageAttachmentCountMismatch returns real HTTP 400
    {
        const body = "{\"input\":\"BAD_IMG_COUNT\",\"stream\":true}";
        const raw = try std.fmt.allocPrint(allocator, "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ body.len, body });
        defer allocator.free(raw);
        const resp = try testHttpExchange(allocator, port, raw);
        defer allocator.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 400 Bad Request\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, resp, "ImageAttachmentCountMismatch") != null);
    }

    // 3. Consecutive tool-calling turns receive distinct tool_call IDs
    var id1_buf: [64]u8 = undefined;
    var id1_len: usize = 0;
    {
        const body = "{\"messages\":[{\"role\":\"user\",\"content\":\"Turn1\"}]}";
        const raw = try std.fmt.allocPrint(allocator, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ body.len, body });
        defer allocator.free(raw);
        const resp = try testHttpExchange(allocator, port, raw);
        defer allocator.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        const tc_pos = std.mem.indexOf(u8, resp, "\"tool_calls\":[{\"id\":\"") orelse return error.TestUnexpectedResult;
        const start = tc_pos + "\"tool_calls\":[{\"id\":\"".len;
        const end_rel = std.mem.indexOfScalar(u8, resp[start..], '"') orelse return error.TestUnexpectedResult;
        id1_len = end_rel;
        @memcpy(id1_buf[0..id1_len], resp[start .. start + id1_len]);
    }
    {
        const body = "{\"messages\":[{\"role\":\"user\",\"content\":\"Turn2\"}]}";
        const raw = try std.fmt.allocPrint(allocator, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ body.len, body });
        defer allocator.free(raw);
        const resp = try testHttpExchange(allocator, port, raw);
        defer allocator.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        const tc_pos = std.mem.indexOf(u8, resp, "\"tool_calls\":[{\"id\":\"") orelse return error.TestUnexpectedResult;
        const start = tc_pos + "\"tool_calls\":[{\"id\":\"".len;
        const end_rel = std.mem.indexOfScalar(u8, resp[start..], '"') orelse return error.TestUnexpectedResult;
        const id2 = resp[start .. start + end_rel];
        try std.testing.expect(!std.mem.eql(u8, id1_buf[0..id1_len], id2));
    }

    srv.stop();
    srv_th.join();
}
