//! Native Zig implementation of Kimi-K3.1-Pro XTML chat renderer (`encoding_k3.py`)
//! and incremental streaming XTML output parser (`think`, `response`, `tools/call/argument/json`).

const std = @import("std");
const ct = @import("../../chat_template.zig");
const tok_mod = @import("../../tokenizer.zig");

const Allocator = std.mem.Allocator;

pub const KIMI_FIRST_SPECIAL_ID: u32 = 163_584;
pub const KIMI_BOS_ID: u32 = 163_584; // [BOS]
pub const KIMI_EOS_ID: u32 = 163_585; // [EOS]
pub const KIMI_END_OF_MSG_ID: u32 = 163_586; // <|end_of_msg|> (primary eos_token_id)
pub const KIMI_OPEN_ID: u32 = 163_587; // <|open|>
pub const KIMI_CLOSE_ID: u32 = 163_588; // <|close|>
pub const KIMI_SEP_ID: u32 = 163_589; // <|sep|>
pub const KIMI_EOT_ID: u32 = 163_593; // [EOT]
pub const KIMI_MEDIA_BEGIN_ID: u32 = 163_602; // <|media_begin|>
pub const KIMI_MEDIA_CONTENT_ID: u32 = 163_603; // <|media_content|>
pub const KIMI_MEDIA_END_ID: u32 = 163_604; // <|media_end|>
pub const KIMI_MEDIA_PAD_ID: u32 = 163_605; // <|media_pad|>
pub const KIMI_PAD_ID: u32 = 163_839; // [PAD]

pub const IMAGE_PLACEHOLDER: []const u8 = "<|kimi_image_placeholder|>";

pub inline fn isStopToken(token_id: u32) bool {
    return token_id == KIMI_END_OF_MSG_ID or token_id == KIMI_EOS_ID or token_id == KIMI_EOT_ID;
}

pub const XtmlSegment = struct {
    text: []u8,
    allow_special: bool = false,
    is_image_slot: bool = false,

    pub fn deinit(self: *XtmlSegment, allocator: Allocator) void {
        allocator.free(self.text);
    }
};

pub const KimiRenderedPrompt = struct {
    segments: []XtmlSegment,
    attachments: []ct.MediaAttachment,
    thinking: bool,

    pub fn deinit(self: *KimiRenderedPrompt, allocator: Allocator) void {
        for (self.segments) |*s| s.deinit(allocator);
        allocator.free(self.segments);
        for (self.attachments) |*a| a.deinit(allocator);
        allocator.free(self.attachments);
    }

    /// Concatenates segments into a single string (for inspection / tests).
    pub fn joinedText(self: *const KimiRenderedPrompt, allocator: Allocator) Allocator.Error![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        for (self.segments) |seg| {
            try out.appendSlice(allocator, seg.text);
        }
        return out.toOwnedSlice(allocator);
    }

    /// Tokenizes a text-only rendered prompt segment-by-segment respecting `allow_special`.
    pub fn tokenizeTextOnly(
        self: *const KimiRenderedPrompt,
        allocator: Allocator,
        tok: *const tok_mod.Tokenizer,
    ) ![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(allocator);
        for (self.segments) |seg| {
            if (seg.is_image_slot) return error.UnexpectedImageSlotInTextOnly;
            try tok.encodeSegment(allocator, seg.text, seg.allow_special, &out);
        }
        return out.toOwnedSlice(allocator);
    }
};

pub const KimiRenderOptions = struct {
    add_generation_prompt: bool = true,
    thinking: bool = true,
    /// One of `"low"`, `"high"`, `"max"` when `thinking` is true.
    thinking_effort: []const u8 = "max",
    tools: ?std.json.Value = null,
    tool_choice: ?std.json.Value = null,
    response_format: ?std.json.Value = null,
};

pub fn mapReasoningEffortToKimi(effort: ct.ReasoningEffort) struct { thinking: bool, effort_str: []const u8 } {
    return switch (effort) {
        .none => .{ .thinking = false, .effort_str = "max" },
        .low => .{ .thinking = true, .effort_str = "low" },
        .medium => .{ .thinking = true, .effort_str = "high" },
        .high => .{ .thinking = true, .effort_str = "high" },
        .xhigh => .{ .thinking = true, .effort_str = "max" },
    };
}

const SegmentBuilder = struct {
    allocator: Allocator,
    list: std.ArrayList(XtmlSegment) = .empty,

    fn deinit(self: *SegmentBuilder) void {
        for (self.list.items) |*s| s.deinit(self.allocator);
        self.list.deinit(self.allocator);
    }

    fn appendSeg(self: *SegmentBuilder, seg_text: []const u8, allow_special: bool, is_image_slot: bool) !void {
        if (seg_text.len == 0 and !is_image_slot) return;
        const dup = try self.allocator.dupe(u8, seg_text);
        errdefer self.allocator.free(dup);
        try self.list.append(self.allocator, .{
            .text = dup,
            .allow_special = allow_special,
            .is_image_slot = is_image_slot,
        });
    }

    fn control(self: *SegmentBuilder, s: []const u8) !void {
        try self.appendSeg(s, true, false);
    }

    fn text(self: *SegmentBuilder, s: []const u8) !void {
        try self.appendSeg(s, false, false);
    }

    fn imageSlot(self: *SegmentBuilder) !void {
        try self.appendSeg(IMAGE_PLACEHOLDER, true, true);
    }

    fn attr(self: *SegmentBuilder, key: []const u8, val: []const u8) !void {
        var kbuf: [128]u8 = undefined;
        const ks = std.fmt.bufPrint(&kbuf, " {s}", .{key}) catch blk: {
            const a = try std.fmt.allocPrint(self.allocator, " {s}", .{key});
            defer self.allocator.free(a);
            try self.text(a);
            break :blk "";
        };
        if (ks.len > 0) try self.text(ks);
        try self.text("=\"");

        var esc: std.ArrayList(u8) = .empty;
        defer esc.deinit(self.allocator);
        for (val) |ch| {
            if (ch == '&') {
                try esc.appendSlice(self.allocator, "&amp;");
            } else if (ch == '"') {
                try esc.appendSlice(self.allocator, "&quot;");
            } else {
                try esc.append(self.allocator, ch);
            }
        }
        try self.text(esc.items);
        try self.text("\"");
    }

    const AttrPair = struct { key: []const u8, val: []const u8 };

    fn openTag(self: *SegmentBuilder, tag: []const u8, attrs: []const AttrPair) !void {
        try self.control("<|open|>");
        try self.text(tag);
        for (attrs) |ap| {
            try self.attr(ap.key, ap.val);
        }
        try self.control("<|sep|>");
    }

    fn closeTag(self: *SegmentBuilder, tag: []const u8) !void {
        try self.control("<|close|>");
        try self.text(tag);
        try self.control("<|sep|>");
    }

    fn endOfMsg(self: *SegmentBuilder) !void {
        try self.control("<|end_of_msg|>");
    }

    fn internalSystemMessage(self: *SegmentBuilder, msg_type: []const u8, body: []const u8) !void {
        try self.openTag("message", &.{
            .{ .key = "role", .val = "system" },
            .{ .key = "type", .val = msg_type },
        });
        try self.text(std.mem.trim(u8, body, " \t\r\n"));
        try self.closeTag("message");
        try self.endOfMsg();
    }
};

fn jsonOptStr(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    if (obj.get(key)) |v| {
        if (v == .string) return v.string;
    }
    return null;
}

fn isTruthyJson(v_opt: ?std.json.Value) bool {
    const v = v_opt orelse return false;
    return switch (v) {
        .null => false,
        .bool => |b| b,
        .integer => |i| i != 0,
        .float => |f| f != 0.0,
        .number_string => |s| s.len > 0 and !std.mem.eql(u8, s, "0"),
        .string => |s| s.len > 0,
        .array => |a| a.items.len > 0,
        .object => |o| o.count() > 0,
    };
}

/// Compact JSON serializer with sorted object keys (`deep_sort_dict` + `separators=(",", ":")`, `ensure_ascii=False`).
pub fn writeCompactSortedJson(allocator: Allocator, out: *std.ArrayList(u8), v: std.json.Value) Allocator.Error!void {
    switch (v) {
        .null => try out.appendSlice(allocator, "null"),
        .bool => |b| try out.appendSlice(allocator, if (b) "true" else "false"),
        .integer => |i| {
            var buf: [32]u8 = undefined;
            const s = std.fmt.bufPrint(&buf, "{d}", .{i}) catch "0";
            try out.appendSlice(allocator, s);
        },
        .float => |f| {
            var buf: [48]u8 = undefined;
            const s = std.fmt.bufPrint(&buf, "{d}", .{f}) catch "0";
            try out.appendSlice(allocator, s);
        },
        .number_string => |s| try out.appendSlice(allocator, s),
        .string => |s| try ct.writeJsonString(allocator, out, s),
        .array => |arr| {
            try out.append(allocator, '[');
            for (arr.items, 0..) |item, idx| {
                if (idx > 0) try out.append(allocator, ',');
                try writeCompactSortedJson(allocator, out, item);
            }
            try out.append(allocator, ']');
        },
        .object => |obj| {
            const keys = try allocator.alloc([]const u8, obj.count());
            defer allocator.free(keys);
            var it = obj.iterator();
            var ki: usize = 0;
            while (it.next()) |entry| : (ki += 1) {
                keys[ki] = entry.key_ptr.*;
            }
            std.mem.sort([]const u8, keys, {}, struct {
                fn less(_: void, a: []const u8, b: []const u8) bool {
                    return std.mem.lessThan(u8, a, b);
                }
            }.less);

            try out.append(allocator, '{');
            for (keys, 0..) |k, idx| {
                if (idx > 0) try out.append(allocator, ',');
                try ct.writeJsonString(allocator, out, k);
                try out.append(allocator, ':');
                try writeCompactSortedJson(allocator, out, obj.get(k).?);
            }
            try out.append(allocator, '}');
        },
    }
}

/// Python `json.dumps(v, ensure_ascii=False)` (default separators `", "` and `": "`).
fn writePythonSpacedJson(allocator: Allocator, out: *std.ArrayList(u8), v: std.json.Value) Allocator.Error!void {
    switch (v) {
        .null => try out.appendSlice(allocator, "null"),
        .bool => |b| try out.appendSlice(allocator, if (b) "true" else "false"),
        .integer => |i| {
            var buf: [32]u8 = undefined;
            const s = std.fmt.bufPrint(&buf, "{d}", .{i}) catch "0";
            try out.appendSlice(allocator, s);
        },
        .float => |f| {
            var buf: [48]u8 = undefined;
            const s = std.fmt.bufPrint(&buf, "{d}", .{f}) catch "0";
            try out.appendSlice(allocator, s);
        },
        .number_string => |s| try out.appendSlice(allocator, s),
        .string => |s| try ct.writeJsonString(allocator, out, s),
        .array => |arr| {
            try out.append(allocator, '[');
            for (arr.items, 0..) |item, idx| {
                if (idx > 0) try out.appendSlice(allocator, ", ");
                try writePythonSpacedJson(allocator, out, item);
            }
            try out.append(allocator, ']');
        },
        .object => |obj| {
            try out.append(allocator, '{');
            var it = obj.iterator();
            var idx: usize = 0;
            while (it.next()) |entry| : (idx += 1) {
                if (idx > 0) try out.appendSlice(allocator, ", ");
                try ct.writeJsonString(allocator, out, entry.key_ptr.*);
                try out.appendSlice(allocator, ": ");
                try writePythonSpacedJson(allocator, out, entry.value_ptr.*);
            }
            try out.append(allocator, '}');
        },
    }
}

fn xtmlTypeOfValue(v: std.json.Value) []const u8 {
    return switch (v) {
        .bool => "boolean",
        .null => "null",
        .integer, .float, .number_string => "number",
        .string => "string",
        .object => "object",
        .array => "array",
    };
}

const XtmlArg = struct {
    key: []u8,
    kind: []const u8,
    text: []u8,

    fn deinit(self: *XtmlArg, allocator: Allocator) void {
        allocator.free(self.key);
        allocator.free(self.text);
    }
};

fn skipJsonWs(s: []const u8, idx: *usize) void {
    while (idx.* < s.len and (s[idx.*] == ' ' or s[idx.*] == '\t' or s[idx.*] == '\n' or s[idx.*] == '\r')) {
        idx.* += 1;
    }
}

fn scanRawJsonValueEnd(s: []const u8, start: usize) ?usize {
    var i = start;
    var depth: usize = 0;
    var in_str = false;
    while (i < s.len) : (i += 1) {
        const c = s[i];
        if (in_str) {
            if (c == '\\') {
                i += 1;
                if (i >= s.len) return null;
            } else if (c == '"') {
                in_str = false;
                if (depth == 0) return i + 1;
            }
            continue;
        }
        switch (c) {
            '"' => in_str = true,
            '{', '[' => depth += 1,
            '}', ']' => {
                if (depth == 0) break;
                depth -= 1;
                if (depth == 0) return i + 1;
            },
            ',', ' ', '\t', '\r', '\n' => {
                if (depth == 0) break;
            },
            else => {},
        }
    }
    if (in_str or depth != 0 or i == start) return null;
    return i;
}

/// Parses a JSON object string one level deep (`encoding_k3.py:_parse_arguments_object`),
/// preserving original JSON literal bytes for non-string values. Returns `null` if not a valid JSON object.
fn tryParseArgumentsObjectString(allocator: Allocator, raw_s: []const u8) Allocator.Error!?[]XtmlArg {
    var idx: usize = 0;
    skipJsonWs(raw_s, &idx);
    if (idx >= raw_s.len or raw_s[idx] != '{') return null;
    idx += 1;
    skipJsonWs(raw_s, &idx);
    if (idx >= raw_s.len) return null;

    var out: std.ArrayList(XtmlArg) = .empty;
    errdefer {
        for (out.items) |*a| a.deinit(allocator);
        out.deinit(allocator);
    }

    if (raw_s[idx] == '}') {
        return try out.toOwnedSlice(allocator);
    }

    while (idx < raw_s.len) {
        const key_end = scanRawJsonValueEnd(raw_s, idx) orelse {
            for (out.items) |*a| a.deinit(allocator);
            out.deinit(allocator);
            return null;
        };
        const key_parsed = std.json.parseFromSlice(std.json.Value, allocator, raw_s[idx..key_end], .{}) catch {
            for (out.items) |*a| a.deinit(allocator);
            out.deinit(allocator);
            return null;
        };
        defer key_parsed.deinit();
        if (key_parsed.value != .string) {
            for (out.items) |*a| a.deinit(allocator);
            out.deinit(allocator);
            return null;
        }
        const key_dup = try allocator.dupe(u8, key_parsed.value.string);
        errdefer allocator.free(key_dup);

        idx = key_end;
        skipJsonWs(raw_s, &idx);
        if (idx >= raw_s.len or raw_s[idx] != ':') {
            allocator.free(key_dup);
            for (out.items) |*a| a.deinit(allocator);
            out.deinit(allocator);
            return null;
        }
        idx += 1;
        skipJsonWs(raw_s, &idx);

        const val_start = idx;
        const val_end = scanRawJsonValueEnd(raw_s, val_start) orelse {
            allocator.free(key_dup);
            for (out.items) |*a| a.deinit(allocator);
            out.deinit(allocator);
            return null;
        };
        const val_parsed = std.json.parseFromSlice(std.json.Value, allocator, raw_s[val_start..val_end], .{
            .parse_numbers = false,
        }) catch {
            allocator.free(key_dup);
            for (out.items) |*a| a.deinit(allocator);
            out.deinit(allocator);
            return null;
        };
        defer val_parsed.deinit();

        const kind = xtmlTypeOfValue(val_parsed.value);
        const val_text = if (val_parsed.value == .string)
            try allocator.dupe(u8, val_parsed.value.string)
        else
            try allocator.dupe(u8, raw_s[val_start..val_end]);

        try out.append(allocator, .{ .key = key_dup, .kind = kind, .text = val_text });

        idx = val_end;
        skipJsonWs(raw_s, &idx);
        if (idx < raw_s.len and raw_s[idx] == '}') {
            return try out.toOwnedSlice(allocator);
        }
        if (idx >= raw_s.len or raw_s[idx] != ',') {
            for (out.items) |*a| a.deinit(allocator);
            out.deinit(allocator);
            return null;
        }
        idx += 1;
        skipJsonWs(raw_s, &idx);
    }

    for (out.items) |*a| a.deinit(allocator);
    out.deinit(allocator);
    return null;
}

fn appendContentValue(
    allocator: Allocator,
    b: *SegmentBuilder,
    msg: std.json.ObjectMap,
    attachments: *std.ArrayList(ct.MediaAttachment),
) !void {
    const content_val = msg.get("content") orelse return;
    switch (content_val) {
        .null => return,
        .string => |s| try b.text(s),
        .array => |arr| {
            const has_reasoning = blk: {
                if (jsonOptStr(msg, "reasoning_content")) |rc| if (rc.len > 0) break :blk true;
                if (jsonOptStr(msg, "reasoning")) |r| if (r.len > 0) break :blk true;
                break :blk false;
            };

            var all_text = true;
            for (arr.items) |part| {
                if (part != .object) return error.InvalidMessage;
                const ptype = jsonOptStr(part.object, "type") orelse "";
                if (!std.mem.eql(u8, ptype, "text") and !std.mem.eql(u8, ptype, "input_text") and !std.mem.eql(u8, ptype, "output_text")) {
                    all_text = false;
                }
            }

            if (!has_reasoning and all_text) {
                var joined: std.ArrayList(u8) = .empty;
                defer joined.deinit(allocator);
                for (arr.items) |part| {
                    try joined.appendSlice(allocator, jsonOptStr(part.object, "text") orelse "");
                }
                try b.text(joined.items);
                return;
            }

            for (arr.items) |part| {
                const pobj = part.object;
                const ptype = jsonOptStr(pobj, "type") orelse "";
                if (std.mem.eql(u8, ptype, "text") or std.mem.eql(u8, ptype, "input_text") or std.mem.eql(u8, ptype, "output_text")) {
                    try b.text(jsonOptStr(pobj, "text") orelse "");
                } else if (std.mem.eql(u8, ptype, "image_url") or std.mem.eql(u8, ptype, "image") or std.mem.eql(u8, ptype, "input_image")) {
                    var url_str: ?[]const u8 = null;
                    var detail_str: ?[]const u8 = null;
                    if (pobj.get("image_url")) |iu| {
                        switch (iu) {
                            .string => |s| url_str = s,
                            .object => |o| {
                                url_str = jsonOptStr(o, "url");
                                detail_str = jsonOptStr(o, "detail");
                            },
                            else => {},
                        }
                    }
                    if (url_str == null) url_str = jsonOptStr(pobj, "image");
                    if (url_str == null) url_str = jsonOptStr(pobj, "url");
                    const u = url_str orelse return error.InvalidMessage;
                    if (u.len == 0) return error.InvalidMessage;

                    const url_dup = try allocator.dupe(u8, u);
                    errdefer allocator.free(url_dup);
                    const det_dup = if (detail_str) |ds| try allocator.dupe(u8, ds) else null;
                    errdefer if (det_dup) |dd| allocator.free(dd);

                    try attachments.append(allocator, .{
                        .kind = .image,
                        .url = url_dup,
                        .detail = det_dup,
                    });
                    try b.imageSlot();
                } else if (std.mem.eql(u8, ptype, "input_audio") or
                    std.mem.eql(u8, ptype, "audio_url") or
                    std.mem.eql(u8, ptype, "audio") or
                    std.mem.eql(u8, ptype, "video_url") or
                    std.mem.eql(u8, ptype, "video") or
                    std.mem.eql(u8, ptype, "input_video"))
                {
                    return error.UnsupportedModality;
                } else {
                    return error.InvalidMessage;
                }
            }
        },
        else => return error.InvalidMessage,
    }
}

fn renderToolDeclare(allocator: Allocator, b: *SegmentBuilder, tools_val: std.json.Value, dynamic: bool) !void {
    var compact: std.ArrayList(u8) = .empty;
    defer compact.deinit(allocator);
    try writeCompactSortedJson(allocator, &compact, tools_val);

    const prefix = if (dynamic)
        "## New Tools Available\n" ++
            "The system dynamically extends the toolset via lazy-loading.\n" ++
            "You have access to all existing and extended tools.\n" ++
            "Here are the specs for the extended tools.\n\n" ++
            "```json\n"
    else
        "# Tools\n" ++
            "Here are the available tools, described in JSONSchema.\n\n" ++
            "```json\n";

    const body = try std.fmt.allocPrint(allocator, "{s}{s}\n```", .{ prefix, compact.items });
    defer allocator.free(body);
    try b.internalSystemMessage("tool-declare", body);
}

const CallIdEntry = struct {
    position: usize, // 1-based
    name: ?[]const u8,
};

fn extractResponseSchema(rf: std.json.Value) ?std.json.Value {
    if (rf != .object) return null;
    const js = rf.object.get("json_schema") orelse return null;
    if (js == .object) {
        if (js.object.get("schema")) |s| return s;
        if (js.object.get("json_schema")) |s| return s;
    }
    return js;
}

/// Renders an OpenAI `messages` slice into Kimi-K3.1-Pro XTML segments + image attachments.
/// Rejects unsupported `audio` / `video` parts with `error.UnsupportedModality`.
pub fn render(
    allocator: Allocator,
    messages: []const std.json.Value,
    opts: KimiRenderOptions,
) !KimiRenderedPrompt {
    var norm_arena = std.heap.ArenaAllocator.init(allocator);
    defer norm_arena.deinit();
    const arena = norm_arena.allocator();

    // 1. Reorder runs of consecutive `role == "tool"` messages to match preceding assistant `tool_calls`
    var ordered: std.ArrayList(std.json.ObjectMap) = .empty;
    var current_call_map: std.StringHashMapUnmanaged(CallIdEntry) = .empty;

    var mi: usize = 0;
    while (mi < messages.len) {
        if (messages[mi] != .object) return error.InvalidMessage;
        const mobj = messages[mi].object;
        const role = jsonOptStr(mobj, "role") orelse return error.InvalidMessage;

        if (std.mem.eql(u8, role, "assistant")) {
            current_call_map.clearRetainingCapacity();
            if (mobj.get("tool_calls")) |tcv| {
                if (tcv == .array) {
                    for (tcv.array.items, 0..) |tc_val, pos0| {
                        if (tc_val != .object) continue;
                        const cid = jsonOptStr(tc_val.object, "id") orelse continue;
                        if (current_call_map.contains(cid)) continue;
                        const fn_name: ?[]const u8 = if (tc_val.object.get("function")) |fv|
                            (if (fv == .object) jsonOptStr(fv.object, "name") else null)
                        else
                            jsonOptStr(tc_val.object, "name");
                        try current_call_map.put(arena, cid, .{ .position = pos0 + 1, .name = fn_name });
                    }
                }
            }
            try ordered.append(arena, mobj);
            mi += 1;
            continue;
        }

        if (!std.mem.eql(u8, role, "tool")) {
            try ordered.append(arena, mobj);
            mi += 1;
            continue;
        }

        const ToolRunItem = struct {
            pos: usize,
            orig_off: usize,
            obj: std.json.ObjectMap,
            resolved_name: ?[]const u8,
        };
        var run: std.ArrayList(ToolRunItem) = .empty;
        var unresolved = false;
        var off: usize = 0;
        while (mi < messages.len) {
            if (messages[mi] != .object) return error.InvalidMessage;
            const tm = messages[mi].object;
            const r = jsonOptStr(tm, "role") orelse break;
            if (!std.mem.eql(u8, r, "tool")) break;

            const cid = jsonOptStr(tm, "tool_call_id") orelse jsonOptStr(tm, "id");
            if (cid != null and current_call_map.get(cid.?) != null) {
                const hit = current_call_map.get(cid.?).?;
                try run.append(arena, .{ .pos = hit.position, .orig_off = off, .obj = tm, .resolved_name = hit.name });
            } else {
                unresolved = true;
                try run.append(arena, .{ .pos = 0, .orig_off = off, .obj = tm, .resolved_name = null });
            }
            off += 1;
            mi += 1;
        }

        if (unresolved) {
            for (run.items) |it| try ordered.append(arena, it.obj);
        } else {
            std.mem.sort(ToolRunItem, run.items, {}, struct {
                fn less(_: void, a: ToolRunItem, b: ToolRunItem) bool {
                    if (a.pos != b.pos) return a.pos < b.pos;
                    return a.orig_off < b.orig_off;
                }
            }.less);
            for (run.items) |it| {
                if (it.resolved_name) |rname| {
                    var copy: std.json.ObjectMap = .empty;
                    var cit = it.obj.iterator();
                    while (cit.next()) |e| try copy.put(arena, e.key_ptr.*, e.value_ptr.*);
                    try copy.put(arena, "tool", .{ .string = rname });
                    if (copy.contains("name")) try copy.put(arena, "name", .{ .string = rname });
                    try ordered.append(arena, copy);
                } else {
                    try ordered.append(arena, it.obj);
                }
            }
        }
    }

    var builder = SegmentBuilder{ .allocator = allocator };
    errdefer builder.deinit();

    var attachments: std.ArrayList(ct.MediaAttachment) = .empty;
    errdefer {
        for (attachments.items) |*a| a.deinit(allocator);
        attachments.deinit(allocator);
    }

    if (isTruthyJson(opts.tools)) {
        try renderToolDeclare(allocator, &builder, opts.tools.?, false);
    }

    if (opts.thinking) {
        const eff = opts.thinking_effort;
        const valid = std.mem.eql(u8, eff, "low") or std.mem.eql(u8, eff, "high") or std.mem.eql(u8, eff, "max");
        const norm_eff = if (valid) eff else "max";
        const body = try std.fmt.allocPrint(
            allocator,
            "`thinking_effort` guides on how much to think in your thinking channel (not including the response channel), " ++
                "supported values include `low`, `medium`, `high`, and `max`.\n" ++
                "Now the system is invoked with `thinking_effort={s}`.",
            .{norm_eff},
        );
        defer allocator.free(body);
        try builder.internalSystemMessage("thinking-effort", body);
    }

    var prev_tool_calls: ?[]const std.json.Value = null;
    var tool_index: usize = 0;

    for (ordered.items) |msg| {
        const raw_role = jsonOptStr(msg, "role") orelse return error.InvalidMessage;
        // Map OpenAI "developer" role cleanly to "system"
        const role = if (std.mem.eql(u8, raw_role, "developer")) "system" else raw_role;

        if (std.mem.eql(u8, role, "user")) {
            if (jsonOptStr(msg, "name")) |nm| {
                if (nm.len > 0) {
                    try builder.openTag("message", &.{ .{ .key = "role", .val = "user" }, .{ .key = "name", .val = nm } });
                } else {
                    try builder.openTag("message", &.{.{ .key = "role", .val = "user" }});
                }
            } else {
                try builder.openTag("message", &.{.{ .key = "role", .val = "user" }});
            }
            try appendContentValue(allocator, &builder, msg, &attachments);
            try builder.closeTag("message");
            try builder.endOfMsg();
        } else if (std.mem.eql(u8, role, "system") and isTruthyJson(msg.get("tools"))) {
            try renderToolDeclare(allocator, &builder, msg.get("tools").?, true);
        } else if (std.mem.eql(u8, role, "system")) {
            if (jsonOptStr(msg, "name")) |nm| {
                if (nm.len > 0) {
                    try builder.openTag("message", &.{ .{ .key = "role", .val = "system" }, .{ .key = "name", .val = nm } });
                } else {
                    try builder.openTag("message", &.{.{ .key = "role", .val = "system" }});
                }
            } else {
                try builder.openTag("message", &.{.{ .key = "role", .val = "system" }});
            }
            try appendContentValue(allocator, &builder, msg, &attachments);
            try builder.closeTag("message");
            try builder.endOfMsg();
        } else if (std.mem.eql(u8, role, "tool")) {
            tool_index += 1;
            var tool_name = jsonOptStr(msg, "tool") orelse jsonOptStr(msg, "name");
            if (tool_name == null and prev_tool_calls != null and tool_index <= prev_tool_calls.?.len) {
                const tc = prev_tool_calls.?[tool_index - 1];
                if (tc == .object) {
                    if (tc.object.get("function")) |fv| {
                        if (fv == .object) tool_name = jsonOptStr(fv.object, "name");
                    } else {
                        tool_name = jsonOptStr(tc.object, "name");
                    }
                }
            }
            const tname = tool_name orelse return error.MissingToolName;
            var ibuf: [24]u8 = undefined;
            const idx_s = std.fmt.bufPrint(&ibuf, "{d}", .{tool_index}) catch "1";
            try builder.openTag("message", &.{
                .{ .key = "role", .val = "tool" },
                .{ .key = "tool", .val = tname },
                .{ .key = "index", .val = idx_s },
            });
            try appendContentValue(allocator, &builder, msg, &attachments);
            try builder.closeTag("message");
            try builder.endOfMsg();
        } else if (std.mem.eql(u8, role, "assistant")) {
            prev_tool_calls = if (msg.get("tool_calls")) |tcv|
                (if (tcv == .array and tcv.array.items.len > 0) tcv.array.items else null)
            else
                null;
            tool_index = 0;

            if (jsonOptStr(msg, "name")) |nm| {
                if (nm.len > 0) {
                    try builder.openTag("message", &.{ .{ .key = "role", .val = "assistant" }, .{ .key = "name", .val = nm } });
                } else {
                    try builder.openTag("message", &.{.{ .key = "role", .val = "assistant" }});
                }
            } else {
                try builder.openTag("message", &.{.{ .key = "role", .val = "assistant" }});
            }

            if (opts.thinking) {
                try builder.openTag("think", &.{});
                const rc_opt: ?[]const u8 = blk: {
                    if (jsonOptStr(msg, "reasoning_content")) |rc| if (rc.len > 0) break :blk rc;
                    if (jsonOptStr(msg, "reasoning")) |r| if (r.len > 0) break :blk r;
                    break :blk null;
                };
                if (rc_opt) |rc| try builder.text(rc);
                try builder.closeTag("think");
            }

            try builder.openTag("response", &.{});
            try appendContentValue(allocator, &builder, msg, &attachments);
            try builder.closeTag("response");

            if (prev_tool_calls) |tcs| {
                try builder.openTag("tools", &.{});
                for (tcs, 0..) |tc_val, tc_i| {
                    if (tc_val != .object) return error.InvalidToolCallArguments;
                    const fn_obj = if (tc_val.object.get("function")) |fv|
                        (if (fv == .object) fv.object else return error.InvalidToolCallArguments)
                    else
                        tc_val.object;
                    const fn_name = jsonOptStr(fn_obj, "name") orelse return error.InvalidToolCallArguments;

                    var ibuf: [24]u8 = undefined;
                    const idx_s = std.fmt.bufPrint(&ibuf, "{d}", .{tc_i + 1}) catch "1";
                    try builder.openTag("call", &.{
                        .{ .key = "tool", .val = fn_name },
                        .{ .key = "index", .val = idx_s },
                    });

                    const args_val = fn_obj.get("arguments") orelse .null;
                    switch (args_val) {
                        .null => {},
                        .string => |arg_str| {
                            if (arg_str.len > 0) {
                                if (try tryParseArgumentsObjectString(allocator, arg_str)) |parsed_args| {
                                    defer {
                                        for (parsed_args) |*pa| pa.deinit(allocator);
                                        allocator.free(parsed_args);
                                    }
                                    for (parsed_args) |pa| {
                                        try builder.openTag("argument", &.{
                                            .{ .key = "key", .val = pa.key },
                                            .{ .key = "type", .val = pa.kind },
                                        });
                                        try builder.text(pa.text);
                                        try builder.closeTag("argument");
                                    }
                                } else {
                                    try builder.openTag("json", &.{.{ .key = "type", .val = "object" }});
                                    try builder.text(arg_str);
                                    try builder.closeTag("json");
                                }
                            }
                        },
                        .object => |aobj| {
                            var ait = aobj.iterator();
                            while (ait.next()) |entry| {
                                const v = entry.value_ptr.*;
                                const kind = xtmlTypeOfValue(v);
                                try builder.openTag("argument", &.{
                                    .{ .key = "key", .val = entry.key_ptr.* },
                                    .{ .key = "type", .val = kind },
                                });
                                if (v == .string) {
                                    try builder.text(v.string);
                                } else {
                                    var vbuf: std.ArrayList(u8) = .empty;
                                    defer vbuf.deinit(allocator);
                                    try writePythonSpacedJson(allocator, &vbuf, v);
                                    try builder.text(vbuf.items);
                                }
                                try builder.closeTag("argument");
                            }
                        },
                        else => return error.InvalidToolCallArguments,
                    }

                    try builder.closeTag("call");
                }
                try builder.closeTag("tools");
            }

            try builder.closeTag("message");
            try builder.endOfMsg();
        } else {
            return error.InvalidMessage;
        }
    }

    if (opts.tool_choice) |tc| {
        if (tc == .string) {
            if (std.mem.eql(u8, tc.string, "required")) {
                try builder.internalSystemMessage(
                    "tool-choice",
                    "The system is invoked with `tool_choice=required`.\nYou MUST call tools in the next message.",
                );
            } else if (std.mem.eql(u8, tc.string, "none")) {
                try builder.internalSystemMessage(
                    "tool-choice",
                    "The system is invoked with `tool_choice=none`.\nYou MUST NOT call any tools in the next message.",
                );
            }
        }
    }

    if (opts.response_format) |rf| {
        const rf_type: []const u8 = switch (rf) {
            .string => |s| s,
            .object => |o| jsonOptStr(o, "type") orelse "",
            else => "",
        };
        if (std.mem.eql(u8, rf_type, "json_object")) {
            try builder.internalSystemMessage(
                "response-format",
                "The system is invoked with `response_format=json_object`.\n" ++
                    "Your response must be raw JSON data without markdown code blocks (```json) or any additional formatting.",
            );
        } else if (std.mem.eql(u8, rf_type, "json_schema")) {
            var sbuf: std.ArrayList(u8) = .empty;
            defer sbuf.deinit(allocator);
            if (extractResponseSchema(rf)) |schema| {
                try writeCompactSortedJson(allocator, &sbuf, schema);
            } else {
                try sbuf.appendSlice(allocator, "null");
            }
            const body = try std.fmt.allocPrint(
                allocator,
                "The system is invoked with `response_format=json_schema`.\n" ++
                    "Your response must be raw JSON data without markdown code blocks (```json) or any additional formatting.\n" ++
                    "The JSON data must match the following schema:\n" ++
                    "```json\n{s}\n```",
                .{sbuf.items},
            );
            defer allocator.free(body);
            try builder.internalSystemMessage("response-format", body);
        }
    }

    if (opts.add_generation_prompt) {
        try builder.openTag("message", &.{.{ .key = "role", .val = "assistant" }});
        try builder.openTag(if (opts.thinking) "think" else "response", &.{});
    }

    return .{
        .segments = try builder.list.toOwnedSlice(allocator),
        .attachments = try attachments.toOwnedSlice(allocator),
        .thinking = opts.thinking,
    };
}

// ============================================================================
// Incremental Streaming XTML Output Parser (`KimiXtmlOutputParser`)
// ============================================================================

pub const KimiXtmlOutputParser = struct {
    const Channel = enum {
        message,
        think,
        response,
        tools,
        call,
        argument,
        json,
    };

    const HeaderMode = enum {
        none,
        opening,
        closing,
    };

    allocator: Allocator,
    stack: std.ArrayList(Channel) = .empty,
    header_mode: HeaderMode = .none,
    header_buf: std.ArrayList(u8) = .empty,

    // Active tool call state
    call_name: std.ArrayList(u8) = .empty,
    call_index: std.ArrayList(u8) = .empty,
    call_args_wire: std.ArrayList(u8) = .empty,
    call_args_count: usize = 0,
    call_raw_json: ?[]u8 = null,

    // Active argument state
    arg_key: std.ArrayList(u8) = .empty,
    arg_type: std.ArrayList(u8) = .empty,
    arg_body: std.ArrayList(u8) = .empty,

    // Multi-byte UTF-8 boundary buffer across BPE tokens
    utf8_pending: [4]u8 = undefined,
    utf8_len: usize = 0,
    tool_call_seq: u32 = 0,
    stopped: bool = false,

    pub fn init(allocator: Allocator, thinking: bool) KimiXtmlOutputParser {
        var p = KimiXtmlOutputParser{ .allocator = allocator };
        p.stack.append(allocator, .message) catch {};
        p.stack.append(allocator, if (thinking) .think else .response) catch {};
        return p;
    }

    pub fn deinit(self: *KimiXtmlOutputParser) void {
        self.stack.deinit(self.allocator);
        self.header_buf.deinit(self.allocator);
        self.call_name.deinit(self.allocator);
        self.call_index.deinit(self.allocator);
        self.call_args_wire.deinit(self.allocator);
        if (self.call_raw_json) |rj| self.allocator.free(rj);
        self.arg_key.deinit(self.allocator);
        self.arg_type.deinit(self.allocator);
        self.arg_body.deinit(self.allocator);
    }

    pub fn isInReasoning(self: *const KimiXtmlOutputParser) bool {
        return self.header_mode == .none and self.topChannel() == .think;
    }

    fn topChannel(self: *const KimiXtmlOutputParser) Channel {
        if (self.stack.items.len == 0) return .message;
        return self.stack.items[self.stack.items.len - 1];
    }

    pub fn feedToken(
        self: *KimiXtmlOutputParser,
        token_id: u32,
        token_bytes: []const u8,
        events: *std.ArrayList(ct.OutputEvent),
    ) Allocator.Error!bool {
        if (self.stopped) return false;

        if (isStopToken(token_id)) {
            try self.flushPendingUtf8(events);
            self.stopped = true;
            return false;
        }

        if (token_id == KIMI_OPEN_ID) {
            try self.flushPendingUtf8(events);
            self.header_mode = .opening;
            self.header_buf.clearRetainingCapacity();
            return true;
        }

        if (token_id == KIMI_CLOSE_ID) {
            try self.flushPendingUtf8(events);
            self.header_mode = .closing;
            self.header_buf.clearRetainingCapacity();
            return true;
        }

        if (token_id == KIMI_SEP_ID) {
            if (self.header_mode == .opening) {
                try self.applyOpenHeader();
            } else if (self.header_mode == .closing) {
                try self.applyCloseHeader(events);
            }
            self.header_mode = .none;
            self.header_buf.clearRetainingCapacity();
            return true;
        }

        // Ignore other special/added control tokens outside text
        if (token_id >= KIMI_FIRST_SPECIAL_ID) {
            return true;
        }

        if (self.header_mode != .none) {
            try self.header_buf.appendSlice(self.allocator, token_bytes);
            return true;
        }

        switch (self.topChannel()) {
            .think, .response => try self.emitStreamingUtf8(token_bytes, events),
            .argument, .json => try self.arg_body.appendSlice(self.allocator, token_bytes),
            else => {},
        }
        return true;
    }

    pub fn finish(self: *KimiXtmlOutputParser, events: *std.ArrayList(ct.OutputEvent)) Allocator.Error!void {
        if (!self.stopped) {
            try self.flushPendingUtf8(events);
            self.stopped = true;
        }
    }

    fn unescapeAttrAlloc(allocator: Allocator, raw: []const u8) Allocator.Error![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        var i: usize = 0;
        while (i < raw.len) {
            if (std.mem.startsWith(u8, raw[i..], "&quot;")) {
                try out.append(allocator, '"');
                i += 6;
            } else if (std.mem.startsWith(u8, raw[i..], "&amp;")) {
                try out.append(allocator, '&');
                i += 5;
            } else {
                try out.append(allocator, raw[i]);
                i += 1;
            }
        }
        return out.toOwnedSlice(allocator);
    }

    fn applyOpenHeader(self: *KimiXtmlOutputParser) Allocator.Error!void {
        const hdr = self.header_buf.items;
        const sp = std.mem.indexOfScalar(u8, hdr, ' ') orelse hdr.len;
        const tag_str = hdr[0..sp];

        const chan: Channel = if (std.mem.eql(u8, tag_str, "think"))
            .think
        else if (std.mem.eql(u8, tag_str, "response"))
            .response
        else if (std.mem.eql(u8, tag_str, "tools"))
            .tools
        else if (std.mem.eql(u8, tag_str, "call"))
            .call
        else if (std.mem.eql(u8, tag_str, "argument"))
            .argument
        else if (std.mem.eql(u8, tag_str, "json"))
            .json
        else
            return;

        if (chan == .call) {
            self.call_name.clearRetainingCapacity();
            self.call_index.clearRetainingCapacity();
            self.call_args_wire.clearRetainingCapacity();
            self.call_args_count = 0;
            if (self.call_raw_json) |rj| {
                self.allocator.free(rj);
                self.call_raw_json = null;
            }
        } else if (chan == .argument or chan == .json) {
            self.arg_key.clearRetainingCapacity();
            self.arg_type.clearRetainingCapacity();
            self.arg_body.clearRetainingCapacity();
        }

        // Parse key="val" attributes
        var at = sp;
        while (at < hdr.len) {
            while (at < hdr.len and hdr[at] == ' ') at += 1;
            if (at >= hdr.len) break;
            const eq_q = std.mem.indexOfPos(u8, hdr, at, "=\"") orelse break;
            const key = hdr[at..eq_q];
            const val_start = eq_q + 2;
            const val_end = std.mem.indexOfScalarPos(u8, hdr, val_start, '"') orelse break;
            const unesc = try unescapeAttrAlloc(self.allocator, hdr[val_start..val_end]);
            defer self.allocator.free(unesc);

            if (chan == .call) {
                if (std.mem.eql(u8, key, "tool")) {
                    try self.call_name.appendSlice(self.allocator, unesc);
                } else if (std.mem.eql(u8, key, "index")) {
                    try self.call_index.appendSlice(self.allocator, unesc);
                }
            } else if (chan == .argument or chan == .json) {
                if (std.mem.eql(u8, key, "key")) {
                    try self.arg_key.appendSlice(self.allocator, unesc);
                } else if (std.mem.eql(u8, key, "type")) {
                    try self.arg_type.appendSlice(self.allocator, unesc);
                }
            }
            at = val_end + 1;
        }

        try self.stack.append(self.allocator, chan);
    }

    fn applyCloseHeader(
        self: *KimiXtmlOutputParser,
        events: *std.ArrayList(ct.OutputEvent),
    ) Allocator.Error!void {
        const tag_str = std.mem.trim(u8, self.header_buf.items, " \t\r\n");
        const closing: ?Channel = if (std.mem.eql(u8, tag_str, "think"))
            .think
        else if (std.mem.eql(u8, tag_str, "response"))
            .response
        else if (std.mem.eql(u8, tag_str, "tools"))
            .tools
        else if (std.mem.eql(u8, tag_str, "call"))
            .call
        else if (std.mem.eql(u8, tag_str, "argument"))
            .argument
        else if (std.mem.eql(u8, tag_str, "json"))
            .json
        else if (std.mem.eql(u8, tag_str, "message"))
            .message
        else
            null;

        const ch = closing orelse return;
        if (self.stack.items.len > 0 and self.topChannel() == ch) {
            _ = self.stack.pop();
        }

        switch (ch) {
            .argument => {
                if (self.call_args_count > 0) try self.call_args_wire.append(self.allocator, ',');
                try ct.writeJsonString(self.allocator, &self.call_args_wire, self.arg_key.items);
                try self.call_args_wire.append(self.allocator, ':');
                if (std.mem.eql(u8, self.arg_type.items, "string") or self.arg_type.items.len == 0) {
                    try ct.writeJsonString(self.allocator, &self.call_args_wire, self.arg_body.items);
                } else {
                    const trimmed = std.mem.trim(u8, self.arg_body.items, " \t\r\n");
                    // Validate non-string JSON literal; fallback to stringified if malformed
                    if (std.json.parseFromSlice(std.json.Value, self.allocator, trimmed, .{ .parse_numbers = false })) |pv| {
                        pv.deinit();
                        try self.call_args_wire.appendSlice(self.allocator, trimmed);
                    } else |_| {
                        try ct.writeJsonString(self.allocator, &self.call_args_wire, self.arg_body.items);
                    }
                }
                self.call_args_count += 1;
            },
            .json => {
                if (self.call_raw_json) |old| self.allocator.free(old);
                self.call_raw_json = try self.allocator.dupe(u8, std.mem.trim(u8, self.arg_body.items, " \t\r\n"));
            },
            .call => {
                if (self.call_name.items.len > 0) {
                    self.tool_call_seq += 1;
                    const id_dup = if (self.call_index.items.len > 0)
                        try std.fmt.allocPrint(self.allocator, "call_{s}", .{self.call_index.items})
                    else
                        try std.fmt.allocPrint(self.allocator, "call_{d}", .{self.tool_call_seq});
                    errdefer self.allocator.free(id_dup);

                    const name_dup = try self.allocator.dupe(u8, self.call_name.items);
                    errdefer self.allocator.free(name_dup);

                    const args_dup = if (self.call_raw_json) |rj|
                        try self.allocator.dupe(u8, rj)
                    else
                        try std.fmt.allocPrint(self.allocator, "{{{s}}}", .{self.call_args_wire.items});
                    errdefer self.allocator.free(args_dup);

                    try events.append(self.allocator, .{
                        .tool_call = .{
                            .id = id_dup,
                            .name = name_dup,
                            .arguments_json = args_dup,
                        },
                    });
                }
            },
            else => {},
        }
    }

    fn emitStreamingUtf8(
        self: *KimiXtmlOutputParser,
        bytes: []const u8,
        events: *std.ArrayList(ct.OutputEvent),
    ) Allocator.Error!void {
        if (bytes.len == 0) return;
        var combined: std.ArrayList(u8) = .empty;
        defer combined.deinit(self.allocator);
        try combined.ensureTotalCapacity(self.allocator, self.utf8_len + bytes.len);
        if (self.utf8_len > 0) {
            try combined.appendSlice(self.allocator, self.utf8_pending[0..self.utf8_len]);
            self.utf8_len = 0;
        }
        try combined.appendSlice(self.allocator, bytes);

        const data = combined.items;
        var cut = data.len;
        const start_check = data.len -| 3;
        var idx = start_check;
        while (idx < data.len) : (idx += 1) {
            const seq_len = std.unicode.utf8ByteSequenceLength(data[idx]) catch continue;
            if (seq_len > data.len - idx) {
                cut = idx;
                break;
            }
        }

        if (cut < data.len) {
            self.utf8_len = data.len - cut;
            @memcpy(self.utf8_pending[0..self.utf8_len], data[cut..]);
        }

        if (cut > 0) {
            const out_slice = try self.allocator.dupe(u8, data[0..cut]);
            errdefer self.allocator.free(out_slice);
            if (self.topChannel() == .think) {
                try events.append(self.allocator, .{ .reasoning_delta = out_slice });
            } else {
                try events.append(self.allocator, .{ .content_delta = out_slice });
            }
        }
    }

    fn flushPendingUtf8(
        self: *KimiXtmlOutputParser,
        events: *std.ArrayList(ct.OutputEvent),
    ) Allocator.Error!void {
        if (self.utf8_len == 0) return;
        self.utf8_len = 0;
        const repl = try self.allocator.dupe(u8, "\u{FFFD}");
        errdefer self.allocator.free(repl);
        if (self.topChannel() == .think) {
            try events.append(self.allocator, .{ .reasoning_delta = repl });
        } else {
            try events.append(self.allocator, .{ .content_delta = repl });
        }
    }
};

// ============================================================================
// Unit Tests
// ============================================================================

test "Kimi XTML rendering matches encoding_k3.py structure, tool reordering, and modality guard" {
    const allocator = std.testing.allocator;

    const req_json =
        \\[
        \\  {"role": "user", "content": "Check Tokyo and Paris weather."},
        \\  {"role": "assistant", "reasoning_content": "Call both.", "content": "", "tool_calls": [
        \\    {"id": "c_tokyo", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Tokyo\",\"days\":1e2}"}},
        \\    {"id": "c_paris", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}
        \\  ]},
        \\  {"role": "tool", "tool_call_id": "c_paris", "content": "Rainy 14C"},
        \\  {"role": "tool", "tool_call_id": "c_tokyo", "content": "Sunny 22C"}
        \\]
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, req_json, .{});
    defer parsed.deinit();

    var rp = try render(allocator, parsed.value.array.items, .{
        .thinking = true,
        .thinking_effort = "high",
        .add_generation_prompt = true,
    });
    defer rp.deinit(allocator);

    const txt = try rp.joinedText(allocator);
    defer allocator.free(txt);

    // Verify thinking_effort system prompt, preserved 1e2 JSON literal, and tool_call_id reordering (Tokyo=1 before Paris=2)
    try std.testing.expect(std.mem.indexOf(u8, txt, "`thinking_effort=high`.") != null);
    try std.testing.expect(std.mem.indexOf(u8, txt, "<|open|>argument key=\"days\" type=\"number\"<|sep|>1e2<|close|>argument<|sep|>") != null);
    const idx_tokyo = std.mem.indexOf(u8, txt, "index=\"1\"<|sep|>Sunny 22C").?;
    const idx_paris = std.mem.indexOf(u8, txt, "index=\"2\"<|sep|>Rainy 14C").?;
    try std.testing.expect(idx_tokyo < idx_paris);
    try std.testing.expect(std.mem.endsWith(u8, txt, "<|open|>message role=\"assistant\"<|sep|><|open|>think<|sep|>"));

    // Audio attachment must return error.UnsupportedModality
    const aud_json =
        \\[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"AAAA","format":"wav"}}]}]
    ;
    const aud_p = try std.json.parseFromSlice(std.json.Value, allocator, aud_json, .{});
    defer aud_p.deinit();
    try std.testing.expectError(error.UnsupportedModality, render(allocator, aud_p.value.array.items, .{}));
}

test "KimiXtmlOutputParser streams reasoning, content, and XTML tool_calls" {
    const allocator = std.testing.allocator;
    var p = KimiXtmlOutputParser.init(allocator, true);
    defer p.deinit();

    var evs: std.ArrayList(ct.OutputEvent) = .empty;
    defer {
        ct.freeEvents(allocator, &evs);
        evs.deinit(allocator);
    }

    try std.testing.expect(p.isInReasoning());
    try std.testing.expect(try p.feedToken(100, "Thinking...", &evs));
    try std.testing.expect(try p.feedToken(KIMI_CLOSE_ID, "<|close|>", &evs));
    try std.testing.expect(try p.feedToken(101, "think", &evs));
    try std.testing.expect(try p.feedToken(KIMI_SEP_ID, "<|sep|>", &evs));

    try std.testing.expect(try p.feedToken(KIMI_OPEN_ID, "<|open|>", &evs));
    try std.testing.expect(try p.feedToken(102, "response", &evs));
    try std.testing.expect(try p.feedToken(KIMI_SEP_ID, "<|sep|>", &evs));
    try std.testing.expect(!p.isInReasoning());
    try std.testing.expect(try p.feedToken(103, "Hello!", &evs));
    try std.testing.expect(try p.feedToken(KIMI_CLOSE_ID, "<|close|>", &evs));
    try std.testing.expect(try p.feedToken(102, "response", &evs));
    try std.testing.expect(try p.feedToken(KIMI_SEP_ID, "<|sep|>", &evs));

    // Tool call: <tools><call tool="get_weather" index="1"><argument key="city" type="string">Tokyo</argument></call></tools>
    try std.testing.expect(try p.feedToken(KIMI_OPEN_ID, "<|open|>", &evs));
    try std.testing.expect(try p.feedToken(104, "tools", &evs));
    try std.testing.expect(try p.feedToken(KIMI_SEP_ID, "<|sep|>", &evs));

    try std.testing.expect(try p.feedToken(KIMI_OPEN_ID, "<|open|>", &evs));
    try std.testing.expect(try p.feedToken(105, "call tool=\"get_weather\" index=\"1\"", &evs));
    try std.testing.expect(try p.feedToken(KIMI_SEP_ID, "<|sep|>", &evs));

    try std.testing.expect(try p.feedToken(KIMI_OPEN_ID, "<|open|>", &evs));
    try std.testing.expect(try p.feedToken(106, "argument key=\"city\" type=\"string\"", &evs));
    try std.testing.expect(try p.feedToken(KIMI_SEP_ID, "<|sep|>", &evs));
    try std.testing.expect(try p.feedToken(107, "Tokyo", &evs));
    try std.testing.expect(try p.feedToken(KIMI_CLOSE_ID, "<|close|>", &evs));
    try std.testing.expect(try p.feedToken(108, "argument", &evs));
    try std.testing.expect(try p.feedToken(KIMI_SEP_ID, "<|sep|>", &evs));

    try std.testing.expect(try p.feedToken(KIMI_CLOSE_ID, "<|close|>", &evs));
    try std.testing.expect(try p.feedToken(109, "call", &evs));
    try std.testing.expect(try p.feedToken(KIMI_SEP_ID, "<|sep|>", &evs));

    try std.testing.expect(try p.feedToken(KIMI_CLOSE_ID, "<|close|>", &evs));
    try std.testing.expect(try p.feedToken(104, "tools", &evs));
    try std.testing.expect(try p.feedToken(KIMI_SEP_ID, "<|sep|>", &evs));

    try std.testing.expect(!try p.feedToken(KIMI_END_OF_MSG_ID, "<|end_of_msg|>", &evs));

    try std.testing.expectEqual(@as(usize, 3), evs.items.len);
    try std.testing.expectEqualStrings("Thinking...", evs.items[0].reasoning_delta);
    try std.testing.expectEqualStrings("Hello!", evs.items[1].content_delta);
    try std.testing.expectEqualStrings("call_1", evs.items[2].tool_call.id);
    try std.testing.expectEqualStrings("get_weather", evs.items[2].tool_call.name);
    try std.testing.expectEqualStrings("{\"city\":\"Tokyo\"}", evs.items[2].tool_call.arguments_json);
}

test "Kimi XTML + TikTokenTokenizer bit-exact parity vs Python tokenization_kimi.py" {
    const allocator = std.testing.allocator;
    const model_dir = "models/Kimi-K3.1-Pro";
    var tok = tok_mod.Tokenizer.initFromModelDir(allocator, model_dir) catch |err| switch (err) {
        error.FileNotFound => return,
        else => return err,
    };
    defer tok.deinit();

    // Case 1: thinking=true, effort=max, Han + literal <|open|> inside user message (escaped via allow_special=false)
    {
        const msgs_json =
            \\[{"role":"user","content":"Compute 17 * 23. Hello 你好 <|open|> literal!"}]
        ;
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, msgs_json, .{});
        defer parsed.deinit();
        var rp = try render(allocator, parsed.value.array.items, .{ .thinking = true, .thinking_effort = "max" });
        defer rp.deinit(allocator);
        const ids = try rp.tokenizeTextOnly(allocator, &tok);
        defer allocator.free(ids);
        const expected = [_]u32{
            163587, 2778,   6244,   878,    14062,  1,      1798,   878,   130400, 59991,  470,    1,      163589,
            63,     130400, 123074, 470,    63,     28560,  418,    1632,  2455,   308,    2704,   306,    651,
            9545,   8491,   347,    2976,   3411,   276,    4503,   8491,  904,    9141,   4661,   3867,   1268,
            1332,   5713,   1268,   50004,  5713,   1268,   19421,  5713,  316,    1268,   5354,   16518,  10048,
            276,    2403,   387,    42070,  472,    1268,   130400, 123074, 470,   105281, 11369,  163588, 2778,
            163589, 163586, 163587, 2778,   6244,   878,    2482,   1,     163589, 38490,  220,    1810,   397,
            220,    2466,   13,     47771,  220,    33845,  22652,  4454,  91,     29,     34459,  0,      163588,
            2778,   163589, 163586, 163587, 2778,   6244,   878,    69702, 1,      163589, 163587, 39964,  163589,
        };
        try std.testing.expectEqualSlices(u32, &expected, ids);
    }

    // Case 2: non-thinking mode
    {
        const msgs_json =
            \\[{"role":"system","content":"Be terse."},{"role":"user","content":"Say hi"}]
        ;
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, msgs_json, .{});
        defer parsed.deinit();
        var rp = try render(allocator, parsed.value.array.items, .{ .thinking = false });
        defer rp.deinit(allocator);
        const ids = try rp.tokenizeTextOnly(allocator, &tok);
        defer allocator.free(ids);
        const expected = [_]u32{
            163587, 2778, 6244,  878,    14062,  1,     163589, 4396,   93330, 13,    163588, 2778, 163589,
            163586, 163587, 2778, 6244,  878,    2482,  1,      163589, 71079, 20910, 163588, 2778, 163589,
            163586, 163587, 2778, 6244,  878,    69702, 1,      163589, 163587, 12092, 163589,
        };
        try std.testing.expectEqualSlices(u32, &expected, ids);
    }

    // Case 3: tools declaration + assistant reasoning + parallel tool_calls + out-of-order tool results
    {
        const msgs_json =
            \\[
            \\  {"role":"user","content":"Weather in Tokyo and Paris?"},
            \\  {
            \\    "role":"assistant",
            \\    "reasoning_content":"Need two calls.",
            \\    "content":"",
            \\    "tool_calls":[
            \\      {"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Tokyo\",\"unit\":\"c\"}"}},
            \\      {"id":"c2","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\",\"unit\":\"c\"}"}}
            \\    ]
            \\  },
            \\  {"role":"tool","tool_call_id":"c2","content":"{\"temp\":18}"},
            \\  {"role":"tool","tool_call_id":"c1","content":"{\"temp\":22}"}
            \\]
        ;
        const tools_json =
            \\[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]
        ;
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, msgs_json, .{});
        defer parsed.deinit();
        const tparsed = try std.json.parseFromSlice(std.json.Value, allocator, tools_json, .{});
        defer tparsed.deinit();
        var rp = try render(allocator, parsed.value.array.items, .{
            .thinking = true,
            .thinking_effort = "low",
            .tools = tparsed.value,
        });
        defer rp.deinit(allocator);
        const ids = try rp.tokenizeTextOnly(allocator, &tok);
        defer allocator.free(ids);
        const expected = [_]u32{
            163587, 2778,   6244,   878,    14062,  1,      1798,   878,    20960,  120083, 677,    1,      163589,
            2,      30391,  198,    12214,  554,    276,    2878,   7697,   11,     11880,  306,    11419,  11438,
            1481,   3251,   5534,   198,    81103,  3879,   22849,  1152,   7471,   618,    21055,  2800,   3923,
            24453,  22849,  27129,  22849,  37666,  22849,  2217,   7471,   2033,   60336,  2020,   2217,   7471,
            3721,   60336,  2020,   2217,   7471,   3879,   16934,  1641,   3251,   163588, 2778,   163589, 163586,
            163587, 2778,   6244,   878,    14062,  1,      1798,   878,    130400, 59991,  470,    1,      163589,
            63,     130400, 123074, 470,    63,     28560,  418,    1632,   2455,   308,    2704,   306,    651,
            9545,   8491,   347,    2976,   3411,   276,    4503,   8491,   904,    9141,   4661,   3867,   1268,
            1332,   5713,   1268,   50004,  5713,   1268,   19421,  5713,   316,    1268,   5354,   16518,  10048,
            276,    2403,   387,    42070,  472,    1268,   130400, 123074, 470,    28,     1332,   11369,  163588,
            2778,   163589, 163586, 163587, 2778,   6244,   878,    2482,   1,      163589, 65512,  306,    40484,
            316,    17374,  30,     163588, 2778,   163589, 163586, 163587, 2778,   6244,   878,    69702,  1,
            163589, 163587, 39964,  163589, 20082,  2069,   9971,   13,     163588, 39964,  163589, 163587, 12092,
            163589, 163588, 12092,  163589, 163587, 25385,  163589, 163587, 10257,  4453,   878,    618,    21055,
            2800,   1,      4002,   878,    16,     1,      163589, 163587, 47185,  2355,   878,    37666,  1,
            1798,   878,    2033,   1,      163589, 39818,  18009,  163588, 47185,  163589, 163587, 47185,  2355,
            878,    8175,   1,      1798,   878,    2033,   1,      163589, 66,     163588, 47185,  163589, 163588,
            10257,  163589, 163587, 10257,  4453,   878,    618,    21055,  2800,   1,      4002,   878,    17,
            1,      163589, 163587, 47185,  2355,   878,    37666,  1,      1798,   878,    2033,   1,      163589,
            113476, 163588, 47185,  163589, 163587, 47185,  2355,   878,    8175,   1,      1798,   878,    2033,
            1,      163589, 66,     163588, 47185,  163589, 163588, 10257,  163589, 163588, 25385,  163589, 163588,
            2778,   163589, 163586, 163587, 2778,   6244,   878,    20960,  1,      4453,   878,    618,    21055,
            2800,   1,      4002,   878,    16,     1,      163589, 8264,   15566,  1289,   2270,   92,     163588,
            2778,   163589, 163586, 163587, 2778,   6244,   878,    20960,  1,      4453,   878,    618,    21055,
            2800,   1,      4002,   878,    17,     1,      163589, 8264,   15566,  1289,   1428,   92,     163588,
            2778,   163589, 163586, 163587, 2778,   6244,   878,    69702,  1,      163589, 163587, 39964,  163589,
        };
        try std.testing.expectEqualSlices(u32, &expected, ids);
    }
}
