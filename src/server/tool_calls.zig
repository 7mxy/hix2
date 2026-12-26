//! Multi-family native tool-calling & structured-output adapters.
//!
//! Each family matches its verified checkpoint chat template / parser contract:
//! - `mistral5`     : delegates to `src/model/mistral5/tools.zig`
//!                    (`[AVAILABLE_TOOLS]`, `[TOOL_CALLS]name[ARGS]{...}`, `[TOOL_RESULTS]`).
//! - `chatml` (Qwen4) & `lfm3`:
//!                    `<tools>` JSON lines, `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>\n</tool_call>`,
//!                    `<tool_response>` (`user` turn for Qwen4 ChatML, `tool` turn for LFM3), `<think>...</think>`.
//! - `deepseek41`   : DeepSeek V4/V4.1 DSML (`<｜DSML｜ calls>`, `<｜DSML｜ invoke name="...">`,
//!                    `<｜DSML｜ parameter name="..." string="true|false">...</｜DSML｜ parameter>`),
//!                    plus unspaced V4 aliases (`<｜DSML｜tool_calls>`, `<｜DSML｜toolcalls>`, `<｜DSML｜tool>`),
//!                    `<｜tool▁output▁begin｜>...<｜tool▁output▁end｜>`, `<think>...</think>`.
//! - `muse_glimmer` : Channel-scoped ATEM (`to=self` reasoning, `to=user`/`to=commentary` content,
//!                    `to=developer` dropped, `to=<tool>` `<atem:function_calls><atem:invoke name="...">`
//!                    `<atem:parameter name="...">VAL</atem:parameter>`).
//! - `inkling2`     : Typed content blocks (`<|message_system|>tool_declare<|content_xml|>[...]<|end_message|>`,
//!                    `<|message_model|><|content_thinking|>...<|end_message|>`,
//!                    `<|message_model|>{name}<|content_invoke_tool_json|>{"args":{...},"name":"..."}<|end_message|>`,
//!                    `<|message_tool|>{name}<|content_text|>...<|end_message|>`).

const std = @import("std");
const model_config = @import("../loader/model_config.zig");
const mistral5_tools = @import("../model/mistral5/tools.zig");
const reasoning = @import("reasoning.zig");

pub const ChatTemplate = model_config.ChatTemplateKind;
pub const ToolCall = mistral5_tools.ToolCall;
pub const ParsedOutput = mistral5_tools.ParsedOutput;
pub const appendJsonValue = mistral5_tools.appendJsonValue;

pub const Protocol = enum {
    mistral5,
    qwen_xml,
    dsml,
    muse_atem,
    inkling2,

    pub fn fromTemplate(tpl: ChatTemplate) Protocol {
        return switch (tpl) {
            .mistral5 => .mistral5,
            .chatml, .lfm3 => .qwen_xml,
            .deepseek41 => .dsml,
            .muse_glimmer => .muse_atem,
            .inkling2 => .inkling2,
        };
    }
};

pub const qwen_think_open = "<think>";
pub const qwen_think_close = "</think>";
pub const qwen_tool_open = "<tool_call>";
pub const qwen_tool_close = "</tool_call>";
pub const qwen_func_prefix = "<function=";
pub const qwen_func_close = "</function>";
pub const qwen_param_prefix = "<parameter=";
pub const qwen_param_close = "</parameter>";

pub const dsml_tag = "｜DSML｜";
pub const dsml_v41_open = "<｜DSML｜ calls>";
pub const dsml_v41_close = "</｜DSML｜ calls>";
pub const dsml_v4_open = "<｜DSML｜tool_calls>";
pub const dsml_v4_close = "</｜DSML｜tool_calls>";
pub const dsml_alt_toolcalls = "<｜DSML｜toolcalls>";
pub const dsml_alt_tool = "<｜DSML｜tool>";
pub const dsml_openers = [_][]const u8{
    dsml_v41_open,
    dsml_v4_open,
    dsml_alt_toolcalls,
    dsml_alt_tool,
};

pub const muse_start = "<|start|>";
pub const muse_message = "<|message|>";
pub const muse_eom = "<|eom|>";
pub const muse_eot = "<|eot|>";

pub const inkling_msg_model = "<|message_model|>";
pub const inkling_msg_user = "<|message_user|>";
pub const inkling_msg_system = "<|message_system|>";
pub const inkling_msg_tool = "<|message_tool|>";
pub const inkling_content_text = "<|content_text|>";
pub const inkling_content_xml = "<|content_xml|>";
pub const inkling_content_thinking = "<|content_thinking|>";
pub const inkling_content_invoke_json = "<|content_invoke_tool_json|>";
pub const inkling_content_invoke_text = "<|content_invoke_tool_text|>";
pub const inkling_content_tool_error = "<|content_tool_error|>";
pub const inkling_end_sampling = "<|content_model_end_sampling|>";
pub const inkling_end_message = "<|end_message|>";

/// Allowlist of special/control tokens that must bypass `skip_special_tokens`
/// during streaming decode so the active family's reasoning/tool parser sees them.
pub fn isSpecialTokenAllowed(tpl: ChatTemplate, raw: []const u8) bool {
    return switch (tpl) {
        .mistral5 => std.mem.eql(u8, raw, mistral5_tools.tool_call_marker) or
            std.mem.eql(u8, raw, mistral5_tools.call_id_marker) or
            std.mem.eql(u8, raw, mistral5_tools.args_marker) or
            std.mem.eql(u8, raw, reasoning.think_open) or
            std.mem.eql(u8, raw, reasoning.think_close),
        .chatml, .lfm3 => std.mem.eql(u8, raw, qwen_think_open) or
            std.mem.eql(u8, raw, qwen_think_close) or
            std.mem.eql(u8, raw, qwen_tool_open) or
            std.mem.eql(u8, raw, qwen_tool_close),
        .deepseek41 => std.mem.eql(u8, raw, qwen_think_open) or
            std.mem.eql(u8, raw, qwen_think_close) or
            std.mem.eql(u8, raw, "<｜DSML｜>") or
            std.mem.indexOf(u8, raw, dsml_tag) != null,
        .muse_glimmer => std.mem.eql(u8, raw, muse_start) or
            std.mem.eql(u8, raw, muse_message) or
            std.mem.eql(u8, raw, muse_eom) or
            std.mem.eql(u8, raw, muse_eot) or
            std.mem.eql(u8, raw, "<atem:function_calls>") or
            std.mem.eql(u8, raw, "</atem:function_calls>"),
        .inkling2 => std.mem.eql(u8, raw, inkling_msg_model) or
            std.mem.eql(u8, raw, inkling_content_text) or
            std.mem.eql(u8, raw, inkling_content_thinking) or
            std.mem.eql(u8, raw, inkling_content_invoke_json) or
            std.mem.eql(u8, raw, inkling_content_invoke_text) or
            std.mem.eql(u8, raw, inkling_content_tool_error) or
            std.mem.eql(u8, raw, inkling_end_sampling) or
            std.mem.eql(u8, raw, inkling_end_message),
    };
}

pub fn makeToolCallId(allocator: std.mem.Allocator, req_id: u64, index: usize) ![]u8 {
    return std.fmt.allocPrint(allocator, "call_{x}_{d}", .{ req_id, index });
}

fn isWs(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\r' or c == '\n';
}

fn isValidToolName(name: []const u8) bool {
    if (name.len == 0) return false;
    for (name) |c| {
        const ok = (c >= 'a' and c <= 'z') or
            (c >= 'A' and c <= 'Z') or
            (c >= '0' and c <= '9') or
            c == '_' or c == '-' or c == '.';
        if (!ok) return false;
    }
    return true;
}

/// Normalized tool definition parsed from either OpenAI (`{type, function:{name, description, parameters}}`)
/// or Anthropic (`{name, description, input_schema}`).
pub const ToolDef = struct {
    name: []const u8,
    description: []const u8,
    parameters: ?std.json.Value,
};

pub fn extractToolDef(tool: std.json.Value) !ToolDef {
    if (tool != .object) return error.InvalidJsonBody;
    const fn_obj = if (tool.object.get("function")) |fv| blk: {
        if (fv != .object) return error.InvalidJsonBody;
        break :blk fv.object;
    } else tool.object;

    const name_v = fn_obj.get("name") orelse return error.InvalidJsonBody;
    if (name_v != .string or !isValidToolName(name_v.string)) return error.InvalidJsonBody;

    var desc: []const u8 = "";
    if (fn_obj.get("description")) |dv| {
        if (dv == .string) {
            desc = dv.string;
        } else if (dv != .null) {
            return error.InvalidJsonBody;
        }
    }
    const params = fn_obj.get("parameters") orelse fn_obj.get("input_schema");
    if (params) |pv| {
        if (pv != .object and pv != .null) return error.InvalidJsonBody;
    }
    return .{
        .name = name_v.string,
        .description = desc,
        .parameters = if (params) |pv| (if (pv == .null) null else pv) else null,
    };
}

/// JSON string serializer with optional HTML-safe escaping matching Inkling-2's `chat_template.jinja`.
fn appendJsonString(allocator: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8, html_safe: bool) !void {
    try out.append(allocator, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            0x08 => try out.appendSlice(allocator, "\\b"),
            0x0c => try out.appendSlice(allocator, "\\f"),
            '&' => if (html_safe) try out.appendSlice(allocator, "\\u0026") else try out.append(allocator, c),
            '<' => if (html_safe) try out.appendSlice(allocator, "\\u003c") else try out.append(allocator, c),
            '>' => if (html_safe) try out.appendSlice(allocator, "\\u003e") else try out.append(allocator, c),
            '\'' => if (html_safe) try out.appendSlice(allocator, "\\u0027") else try out.append(allocator, c),
            else => {
                if (c < 0x20) {
                    var buf: [6]u8 = undefined;
                    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{c}));
                } else {
                    try out.append(allocator, c);
                }
            },
        }
    }
    try out.append(allocator, '"');
}

fn appendJsonValueSorted(allocator: std.mem.Allocator, out: *std.ArrayList(u8), value: std.json.Value, html_safe: bool) !void {
    switch (value) {
        .null => try out.appendSlice(allocator, "null"),
        .bool => |b| try out.appendSlice(allocator, if (b) "true" else "false"),
        .integer => |i| {
            var buf: [64]u8 = undefined;
            try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "{d}", .{i}));
        },
        .float => |f| {
            var buf: [128]u8 = undefined;
            try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "{d}", .{f}));
        },
        .number_string => |s| try out.appendSlice(allocator, s),
        .string => |s| try appendJsonString(allocator, out, s, html_safe),
        .array => |arr| {
            try out.append(allocator, '[');
            for (arr.items, 0..) |item, i| {
                if (i != 0) try out.append(allocator, ',');
                try appendJsonValueSorted(allocator, out, item, html_safe);
            }
            try out.append(allocator, ']');
        },
        .object => |obj| {
            var keys = try allocator.alloc([]const u8, obj.count());
            defer allocator.free(keys);
            var it = obj.iterator();
            var idx: usize = 0;
            while (it.next()) |entry| : (idx += 1) keys[idx] = entry.key_ptr.*;
            std.mem.sort([]const u8, keys, {}, struct {
                fn lt(_: void, a: []const u8, b: []const u8) bool {
                    return std.mem.lessThan(u8, a, b);
                }
            }.lt);
            try out.append(allocator, '{');
            for (keys, 0..) |k, i| {
                if (i != 0) try out.append(allocator, ',');
                try appendJsonString(allocator, out, k, html_safe);
                try out.append(allocator, ':');
                try appendJsonValueSorted(allocator, out, obj.get(k).?, html_safe);
            }
            try out.append(allocator, '}');
        },
    }
}

fn appendToolDefJson(allocator: std.mem.Allocator, out: *std.ArrayList(u8), def: ToolDef, include_type: bool, html_safe: bool, sorted: bool) !void {
    try out.append(allocator, '{');
    if (sorted) {
        try out.appendSlice(allocator, "\"description\":");
        try appendJsonString(allocator, out, def.description, html_safe);
        try out.appendSlice(allocator, ",\"name\":");
        try appendJsonString(allocator, out, def.name, html_safe);
        try out.appendSlice(allocator, ",\"parameters\":");
        if (def.parameters) |p| {
            try appendJsonValueSorted(allocator, out, p, html_safe);
        } else {
            try out.appendSlice(allocator, "{}");
        }
        if (include_type) try out.appendSlice(allocator, ",\"type\":\"function\"");
    } else {
        try out.appendSlice(allocator, "\"name\": ");
        try appendJsonString(allocator, out, def.name, html_safe);
        try out.appendSlice(allocator, ", \"description\": ");
        try appendJsonString(allocator, out, def.description, html_safe);
        try out.appendSlice(allocator, ", \"parameters\": ");
        if (def.parameters) |p| {
            try appendJsonValue(allocator, out, p);
        } else {
            try out.appendSlice(allocator, "{}");
        }
        if (include_type) try out.appendSlice(allocator, ", \"type\": \"function\"");
    }
    try out.append(allocator, '}');
}

/// Renders Mistral-5 `[AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS]` for OpenAI or Anthropic tool arrays.
pub fn appendMistralAvailableToolsAny(allocator: std.mem.Allocator, out: *std.ArrayList(u8), tools: std.json.Value) !void {
    if (tools == .null) return;
    if (tools != .array) return error.InvalidJsonBody;
    if (tools.array.items.len == 0) return;

    // OpenAI-shaped tools can go straight through `mistral5_tools.appendAvailableTools`
    // to preserve its exact escaping guarantees.
    var all_openai = true;
    for (tools.array.items) |t| {
        if (t != .object or t.object.get("function") == null) {
            all_openai = false;
            break;
        }
    }
    if (all_openai) return mistral5_tools.appendAvailableTools(allocator, out, tools);

    try out.appendSlice(allocator, mistral5_tools.available_tools_marker);
    try out.append(allocator, '[');
    for (tools.array.items, 0..) |t, i| {
        if (i != 0) try out.append(allocator, ',');
        const def = try extractToolDef(t);
        try out.appendSlice(allocator, "{\"type\":\"function\",\"function\":{\"name\":");
        try appendJsonString(allocator, out, def.name, false);
        try out.appendSlice(allocator, ",\"description\":");
        try appendJsonString(allocator, out, def.description, false);
        try out.appendSlice(allocator, ",\"parameters\":");
        if (def.parameters) |p| try appendJsonValue(allocator, out, p) else try out.appendSlice(allocator, "{}");
        try out.appendSlice(allocator, "}}");
    }
    try out.append(allocator, ']');
    try out.appendSlice(allocator, mistral5_tools.available_tools_end_marker);
}

fn appendParamValueText(allocator: std.mem.Allocator, out: *std.ArrayList(u8), value: std.json.Value) !void {
    switch (value) {
        .string => |s| try out.appendSlice(allocator, s),
        .bool => |b| try out.appendSlice(allocator, if (b) "true" else "false"),
        .null => try out.appendSlice(allocator, "null"),
        .integer => |i| {
            var buf: [64]u8 = undefined;
            try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "{d}", .{i}));
        },
        .float => |f| {
            var buf: [128]u8 = undefined;
            try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "{d}", .{f}));
        },
        .number_string => |s| try out.appendSlice(allocator, s),
        .array, .object => try appendJsonValue(allocator, out, value),
    }
}

/// Appends tool definitions formatted for the active model family's system prompt.
pub fn appendToolsDeclaration(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    tpl: ChatTemplate,
    tools: std.json.Value,
    tool_choice_hint: ?[]const u8,
) !void {
    if (tools == .null) return;
    if (tools != .array) return error.InvalidJsonBody;
    if (tools.array.items.len == 0) return;

    switch (tpl) {
        .mistral5 => try appendMistralAvailableToolsAny(allocator, out, tools),
        .chatml => {
            try out.appendSlice(allocator, "# Tools\n\nYou have access to the following functions:\n\n<tools>\n");
            for (tools.array.items) |t| {
                const def = try extractToolDef(t);
                try appendToolDefJson(allocator, out, def, false, false, false);
                try out.append(allocator, '\n');
            }
            try out.appendSlice(
                allocator,
                "</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n</tool_call>",
            );
        },
        .lfm3 => {
            // Matches LiquidAI/d1-2B & LFM3 chat_template.jinja verbatim.
            try out.appendSlice(allocator, "<tools>\n");
            for (tools.array.items, 0..) |t, i| {
                if (i != 0) try out.append(allocator, '\n');
                const def = try extractToolDef(t);
                try appendToolDefJson(allocator, out, def, false, false, false);
            }
            try out.appendSlice(allocator, "\n</tools>");
        },
        .deepseek41 => {
            // Matches DeepSeek V4.1 spaced DSML format (vllm/parser/deepseek_v41.py).
            try out.appendSlice(
                allocator,
                "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n" ++
                    "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$FUNCTION_NAME\">\n" ++
                    "<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n" ++
                    "</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\n" ++
                    "String parameters use string=\"true\"; numbers, booleans, arrays, and objects use JSON with string=\"false\".\n\n",
            );
            for (tools.array.items) |t| {
                const def = try extractToolDef(t);
                try appendToolDefJson(allocator, out, def, false, false, false);
                try out.append(allocator, '\n');
            }
        },
        .muse_glimmer => {
            // Matches tool_chat_template_muse_glimmer.jinja (`render_tool_defs`).
            try out.appendSlice(
                allocator,
                "In this environment you have access to a set of tools you can use to answer the user's question.\n\n" ++
                    "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n" ++
                    "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n" ++
                    "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n" ++
                    "</atem:invoke>\n</atem:function_calls>\n\n" ++
                    "String and scalar parameters should be specified as is, while lists and objects should use JSON format. " ++
                    "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n" ++
                    "Here are the functions available in JSONSchema format:\n// Tool metadata\n",
            );
            var seen_ns = std.ArrayList([]const u8).empty;
            defer seen_ns.deinit(allocator);
            for (tools.array.items) |t| {
                const def = try extractToolDef(t);
                const dot = std.mem.indexOfScalar(u8, def.name, '.');
                const ns = if (dot) |d| def.name[0..d] else def.name;
                var found = false;
                for (seen_ns.items) |prev| {
                    if (std.mem.eql(u8, prev, ns)) {
                        found = true;
                        break;
                    }
                }
                if (!found) try seen_ns.append(allocator, ns);
            }
            for (seen_ns.items) |ns| {
                try out.appendSlice(allocator, "{\"name\": ");
                try appendJsonString(allocator, out, ns, false);
                try out.appendSlice(allocator, ", \"description\": \"\"}\n");
            }
            try out.appendSlice(allocator, "// Function schemas");
            for (tools.array.items) |t| {
                const def = try extractToolDef(t);
                try out.append(allocator, '\n');
                try appendToolDefJson(allocator, out, def, false, false, false);
            }
        },
        .inkling2 => {
            // Matches Inkling-2-Mini chat_template.jinja (`tool_declare` + HTML-safe sorted JSON).
            try out.appendSlice(allocator, inkling_msg_system);
            try out.appendSlice(allocator, "tool_declare");
            try out.appendSlice(allocator, inkling_content_xml);
            try out.append(allocator, '[');
            for (tools.array.items, 0..) |t, i| {
                if (i != 0) try out.append(allocator, ',');
                const def = try extractToolDef(t);
                try appendToolDefJson(allocator, out, def, true, true, true);
            }
            try out.append(allocator, ']');
            try out.appendSlice(allocator, inkling_end_message);
            if (tool_choice_hint) |hint| {
                if (hint.len > 0) {
                    try out.appendSlice(allocator, inkling_msg_system);
                    try out.appendSlice(allocator, inkling_content_text);
                    try out.appendSlice(allocator, hint);
                    try out.appendSlice(allocator, inkling_end_message);
                }
            }
            return;
        },
    }

    if (tool_choice_hint) |hint| {
        if (hint.len > 0) {
            try out.appendSlice(allocator, "\n");
            try out.appendSlice(allocator, hint);
        }
    }
}

/// Appends Muse Glimmer `# Valid recipients: ...` footer matching `render_system_meta`.
pub fn appendMuseValidRecipients(allocator: std.mem.Allocator, out: *std.ArrayList(u8), tools: ?std.json.Value) !void {
    try out.appendSlice(allocator, "# Valid recipients: \"self\"");
    if (tools) |tv| {
        if (tv == .array and tv.array.items.len > 0) {
            var seen_ns = std.ArrayList([]const u8).empty;
            defer seen_ns.deinit(allocator);
            for (tv.array.items) |t| {
                const def = extractToolDef(t) catch continue;
                const dot = std.mem.indexOfScalar(u8, def.name, '.');
                const ns = if (dot) |d| def.name[0..d] else def.name;
                var found = false;
                for (seen_ns.items) |prev| {
                    if (std.mem.eql(u8, prev, ns)) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    try seen_ns.append(allocator, ns);
                    try out.appendSlice(allocator, ", \"");
                    try out.appendSlice(allocator, ns);
                    try out.appendSlice(allocator, ".*\"");
                }
            }
        }
    }
    try out.appendSlice(allocator, ", \"user\".");
}

const NormalizedCall = struct {
    name: []const u8,
    args_val: ?std.json.Value,
    owned_parsed: ?std.json.Parsed(std.json.Value) = null,

    fn deinit(self: *NormalizedCall) void {
        if (self.owned_parsed) |*p| p.deinit();
    }
};

fn normalizeHistoryCall(allocator: std.mem.Allocator, call: std.json.Value) !NormalizedCall {
    if (call != .object) return error.InvalidJsonBody;
    const fn_obj = if (call.object.get("function")) |fv| blk: {
        if (fv != .object) return error.InvalidJsonBody;
        break :blk fv.object;
    } else call.object;
    const name_v = fn_obj.get("name") orelse return error.InvalidJsonBody;
    if (name_v != .string or !isValidToolName(name_v.string)) return error.InvalidJsonBody;
    const raw_args = fn_obj.get("arguments") orelse fn_obj.get("input") orelse return .{
        .name = name_v.string,
        .args_val = null,
    };
    if (raw_args == .null) return .{ .name = name_v.string, .args_val = null };
    if (raw_args == .string) {
        if (raw_args.string.len == 0) return .{ .name = name_v.string, .args_val = null };
        const parsed = std.json.parseFromSlice(std.json.Value, allocator, raw_args.string, .{ .parse_numbers = false }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidJsonBody,
        };
        if (parsed.value != .object and parsed.value != .array) {
            var p = parsed;
            p.deinit();
            return error.InvalidJsonBody;
        }
        return .{ .name = name_v.string, .args_val = parsed.value, .owned_parsed = parsed };
    }
    if (raw_args != .object and raw_args != .array) return error.InvalidJsonBody;
    return .{ .name = name_v.string, .args_val = raw_args };
}

/// Renders one assistant `tool_calls` array (or Anthropic `tool_use` entry) in the family's native format.
pub fn appendToolCallHistory(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    tpl: ChatTemplate,
    tool_calls: std.json.Value,
) !void {
    if (tool_calls == .null) return;
    if (tool_calls != .array) return error.InvalidJsonBody;
    if (tool_calls.array.items.len == 0) return;

    if (tpl == .mistral5) {
        // Support Anthropic `tool_use` items (`{name, input}`) as well as OpenAI items.
        var all_openai = true;
        for (tool_calls.array.items) |c| {
            if (c != .object or c.object.get("function") == null) {
                all_openai = false;
                break;
            }
        }
        if (all_openai) return mistral5_tools.appendToolCallHistory(allocator, out, tool_calls);
        for (tool_calls.array.items) |c| {
            var nc = try normalizeHistoryCall(allocator, c);
            defer nc.deinit();
            try out.appendSlice(allocator, mistral5_tools.tool_call_marker);
            try out.appendSlice(allocator, nc.name);
            try out.appendSlice(allocator, mistral5_tools.args_marker);
            if (nc.args_val) |av| try appendJsonValue(allocator, out, av) else try out.appendSlice(allocator, "{}");
        }
        return;
    }

    for (tool_calls.array.items, 0..) |c, i| {
        var nc = try normalizeHistoryCall(allocator, c);
        defer nc.deinit();
        switch (tpl) {
            .mistral5 => unreachable,
            .chatml, .lfm3 => {
                if (i != 0) try out.appendSlice(allocator, if (tpl == .lfm3) "\n\n" else "\n");
                try out.appendSlice(allocator, "<tool_call>\n<function=");
                try out.appendSlice(allocator, nc.name);
                try out.appendSlice(allocator, ">\n");
                if (nc.args_val) |av| {
                    if (av == .object) {
                        var it = av.object.iterator();
                        while (it.next()) |entry| {
                            try out.appendSlice(allocator, "<parameter=");
                            try out.appendSlice(allocator, entry.key_ptr.*);
                            try out.appendSlice(allocator, ">\n");
                            try appendParamValueText(allocator, out, entry.value_ptr.*);
                            try out.appendSlice(allocator, "\n</parameter>\n");
                        }
                    }
                }
                try out.appendSlice(allocator, "</function>\n</tool_call>");
            },
            .deepseek41 => {
                if (i == 0) try out.appendSlice(allocator, dsml_v41_open ++ "\n");
                try out.appendSlice(allocator, "<｜DSML｜ invoke name=\"");
                try out.appendSlice(allocator, nc.name);
                try out.appendSlice(allocator, "\">\n");
                if (nc.args_val) |av| {
                    if (av == .object) {
                        var it = av.object.iterator();
                        while (it.next()) |entry| {
                            const is_str = entry.value_ptr.* == .string;
                            try out.appendSlice(allocator, "<｜DSML｜ parameter name=\"");
                            try out.appendSlice(allocator, entry.key_ptr.*);
                            try out.appendSlice(allocator, if (is_str) "\" string=\"true\">" else "\" string=\"false\">");
                            try appendParamValueText(allocator, out, entry.value_ptr.*);
                            try out.appendSlice(allocator, "</｜DSML｜ parameter>\n");
                        }
                    }
                }
                try out.appendSlice(allocator, "</｜DSML｜ invoke>\n");
                if (i + 1 == tool_calls.array.items.len) try out.appendSlice(allocator, dsml_v41_close);
            },
            .muse_glimmer => {
                try out.appendSlice(allocator, "<|start|>assistant to=");
                try out.appendSlice(allocator, nc.name);
                try out.appendSlice(allocator, "<|message|><atem:function_calls>\n<atem:invoke name=\"");
                try out.appendSlice(allocator, nc.name);
                try out.appendSlice(allocator, "\">\n");
                if (nc.args_val) |av| {
                    if (av == .object) {
                        var it = av.object.iterator();
                        while (it.next()) |entry| {
                            try out.appendSlice(allocator, "<atem:parameter name=\"");
                            try out.appendSlice(allocator, entry.key_ptr.*);
                            try out.appendSlice(allocator, "\">");
                            try appendParamValueText(allocator, out, entry.value_ptr.*);
                            try out.appendSlice(allocator, "</atem:parameter>\n");
                        }
                    }
                }
                try out.appendSlice(allocator, "</atem:invoke>\n</atem:function_calls>");
                try out.appendSlice(allocator, if (i + 1 == tool_calls.array.items.len) muse_eot else muse_eom);
            },
            .inkling2 => {
                try out.appendSlice(allocator, inkling_msg_model);
                try out.appendSlice(allocator, nc.name);
                try out.appendSlice(allocator, inkling_content_invoke_json);
                try out.appendSlice(allocator, "{\"args\":");
                if (nc.args_val) |av| {
                    try appendJsonValueSorted(allocator, out, av, true);
                } else {
                    try out.appendSlice(allocator, "{}");
                }
                try out.appendSlice(allocator, ",\"name\":");
                try appendJsonString(allocator, out, nc.name, true);
                try out.appendSlice(allocator, "}");
                try out.appendSlice(allocator, inkling_end_message);
            },
        }
    }
}

/// Opens a tool-result turn for the active model family; pair with `appendToolResultClose`.
pub fn appendToolResultOpen(allocator: std.mem.Allocator, out: *std.ArrayList(u8), tpl: ChatTemplate, tool_name: []const u8) !void {
    switch (tpl) {
        .mistral5 => try out.appendSlice(allocator, "[TOOL_RESULTS]"),
        .chatml => try out.appendSlice(allocator, "<|im_start|>user\n<tool_response>\n"),
        .lfm3 => try out.appendSlice(allocator, "<|im_start|>tool\n<tool_response>\n"),
        .deepseek41 => try out.appendSlice(allocator, "<｜tool▁output▁begin｜>"),
        .muse_glimmer => {
            try out.appendSlice(allocator, "<|start|>tool ");
            try out.appendSlice(allocator, tool_name);
            try out.appendSlice(allocator, "<|message|><tool_output name=\"");
            try out.appendSlice(allocator, tool_name);
            try out.appendSlice(allocator, "\">\n");
        },
        .inkling2 => {
            try out.appendSlice(allocator, inkling_msg_tool);
            try out.appendSlice(allocator, tool_name);
            try out.appendSlice(allocator, inkling_content_text);
        },
    }
}

pub fn appendToolResultClose(allocator: std.mem.Allocator, out: *std.ArrayList(u8), tpl: ChatTemplate) !void {
    switch (tpl) {
        .mistral5 => try out.appendSlice(allocator, "[/TOOL_RESULTS]"),
        .chatml => try out.appendSlice(allocator, "\n</tool_response>\n<|im_end|>\n"),
        .lfm3 => try out.appendSlice(allocator, "\n</tool_response><|im_end|>\n"),
        .deepseek41 => try out.appendSlice(allocator, "<｜tool▁output▁end｜>"),
        .muse_glimmer => try out.appendSlice(allocator, "\n</tool_output><|eot|>"),
        .inkling2 => try out.appendSlice(allocator, inkling_end_message),
    }
}

// ---------------------------------------------------------------------------
// Non-streaming output parsers (matching verified vLLM / HF specs)
// ---------------------------------------------------------------------------

fn emptyParsedOutput(allocator: std.mem.Allocator, raw: []const u8) !ParsedOutput {
    const content = try allocator.dupe(u8, raw);
    errdefer allocator.free(content);
    const calls = try allocator.alloc(ToolCall, 0);
    return .{ .content = content, .calls = calls };
}

fn freeCalls(allocator: std.mem.Allocator, calls: *std.ArrayList(ToolCall)) void {
    for (calls.items) |*call| call.deinit(allocator);
    calls.deinit(allocator);
}

fn trimWrappingNewlines(v: []const u8) []const u8 {
    var s = v;
    if (s.len > 0 and s[0] == '\n') s = s[1..];
    if (s.len > 0 and s[s.len - 1] == '\n') s = s[0 .. s.len - 1];
    return s;
}

/// Parse Qwen3/Qwen4 & LFM3 XML tool calls:
/// `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>\n</tool_call>`
fn parseQwenXmlFallible(allocator: std.mem.Allocator, req_id: u64, raw: []const u8) !ParsedOutput {
    const first = std.mem.indexOf(u8, raw, qwen_tool_open) orelse return emptyParsedOutput(allocator, raw);
    var content_buf = std.ArrayList(u8).empty;
    errdefer content_buf.deinit(allocator);
    try content_buf.appendSlice(allocator, raw[0..first]);

    var calls = std.ArrayList(ToolCall).empty;
    errdefer freeCalls(allocator, &calls);

    var cursor = first;
    while (cursor < raw.len) {
        while (cursor < raw.len and isWs(raw[cursor])) cursor += 1;
        if (cursor >= raw.len) break;
        if (!std.mem.startsWith(u8, raw[cursor..], qwen_tool_open)) return error.InvalidToolCall;
        cursor += qwen_tool_open.len;
        while (cursor < raw.len and isWs(raw[cursor])) cursor += 1;
        if (!std.mem.startsWith(u8, raw[cursor..], qwen_func_prefix)) return error.InvalidToolCall;
        cursor += qwen_func_prefix.len;
        const name_end = std.mem.indexOfScalarPos(u8, raw, cursor, '>') orelse return error.InvalidToolCall;
        const fn_name = std.mem.trim(u8, raw[cursor..name_end], " \t\r\n");
        if (!isValidToolName(fn_name)) return error.InvalidToolCall;
        cursor = name_end + 1;

        var args_json = std.ArrayList(u8).empty;
        errdefer args_json.deinit(allocator);
        try args_json.append(allocator, '{');
        var first_param = true;
        var saw_func_close = false;

        while (cursor < raw.len) {
            while (cursor < raw.len and isWs(raw[cursor])) cursor += 1;
            if (std.mem.startsWith(u8, raw[cursor..], qwen_func_close)) {
                cursor += qwen_func_close.len;
                saw_func_close = true;
                break;
            }
            if (!std.mem.startsWith(u8, raw[cursor..], qwen_param_prefix)) return error.InvalidToolCall;
            cursor += qwen_param_prefix.len;
            const p_end = std.mem.indexOfScalarPos(u8, raw, cursor, '>') orelse return error.InvalidToolCall;
            const p_name = std.mem.trim(u8, raw[cursor..p_end], " \t\r\n");
            if (p_name.len == 0) return error.InvalidToolCall;
            cursor = p_end + 1;

            const close_idx = std.mem.indexOfPos(u8, raw, cursor, qwen_param_close);
            const next_p_idx = std.mem.indexOfPos(u8, raw, cursor, qwen_param_prefix);
            const val_end = if (close_idx) |ci|
                (if (next_p_idx) |ni| @min(ci, ni) else ci)
            else
                return error.InvalidToolCall;
            const val = trimWrappingNewlines(raw[cursor..val_end]);
            cursor = if (close_idx != null and val_end == close_idx.?) val_end + qwen_param_close.len else val_end;

            if (!first_param) try args_json.append(allocator, ',');
            first_param = false;
            try appendJsonString(allocator, &args_json, p_name, false);
            try args_json.append(allocator, ':');
            try appendJsonString(allocator, &args_json, val, false);
        }
        if (!saw_func_close) return error.InvalidToolCall;
        try args_json.append(allocator, '}');
        while (cursor < raw.len and isWs(raw[cursor])) cursor += 1;
        if (!std.mem.startsWith(u8, raw[cursor..], qwen_tool_close)) return error.InvalidToolCall;
        cursor += qwen_tool_close.len;

        const id = try makeToolCallId(allocator, req_id, calls.items.len);
        errdefer allocator.free(id);
        const owned_name = try allocator.dupe(u8, fn_name);
        errdefer allocator.free(owned_name);
        const owned_args = try args_json.toOwnedSlice(allocator);
        errdefer allocator.free(owned_args);
        try calls.append(allocator, .{ .id = id, .name = owned_name, .arguments = owned_args });
    }

    if (calls.items.len == 0) return error.InvalidToolCall;
    return .{
        .content = try content_buf.toOwnedSlice(allocator),
        .calls = try calls.toOwnedSlice(allocator),
    };
}

/// Append a DSML / ATEM parameter value as JSON:
/// if `force_string` is true, always quote as string; otherwise try JSON parse and fall back to string.
fn appendTypedJsonParam(allocator: std.mem.Allocator, out: *std.ArrayList(u8), val: []const u8, force_string: bool) !void {
    if (force_string) {
        try appendJsonString(allocator, out, val, false);
        return;
    }
    const trimmed = std.mem.trim(u8, val, " \t\r\n");
    if (trimmed.len > 0) {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        if (std.json.parseFromSlice(std.json.Value, arena.allocator(), trimmed, .{ .parse_numbers = false })) |parsed| {
            _ = parsed;
            try out.appendSlice(allocator, trimmed);
            return;
        } else |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {},
        }
    }
    try appendJsonString(allocator, out, val, false);
}

const MatchSpan = struct { index: usize, len: usize };

fn findDsmlOpen(raw: []const u8, start: usize) ?MatchSpan {
    var best: ?MatchSpan = null;
    for (dsml_openers) |op| {
        if (std.mem.indexOfPos(u8, raw, start, op)) |idx| {
            if (best == null or idx < best.?.index) best = .{ .index = idx, .len = op.len };
        }
    }
    return best;
}

fn parseAttrValue(tag_attrs: []const u8, attr_name: []const u8) ?[]const u8 {
    var pos: usize = 0;
    while (pos < tag_attrs.len) {
        while (pos < tag_attrs.len and isWs(tag_attrs[pos])) pos += 1;
        const eq = std.mem.indexOfScalarPos(u8, tag_attrs, pos, '=') orelse return null;
        const key = std.mem.trim(u8, tag_attrs[pos..eq], " \t\r\n");
        pos = eq + 1;
        while (pos < tag_attrs.len and isWs(tag_attrs[pos])) pos += 1;
        if (pos >= tag_attrs.len or tag_attrs[pos] != '"') return null;
        pos += 1;
        const end_q = std.mem.indexOfScalarPos(u8, tag_attrs, pos, '"') orelse return null;
        const val = tag_attrs[pos..end_q];
        if (std.mem.eql(u8, key, attr_name)) return val;
        pos = end_q + 1;
    }
    return null;
}

fn matchPrefixAny(slice: []const u8, prefixes: []const []const u8) ?usize {
    for (prefixes) |p| {
        if (std.mem.startsWith(u8, slice, p)) return p.len;
    }
    return null;
}

fn findAny(raw: []const u8, start: usize, needles: []const []const u8) ?MatchSpan {
    var best: ?MatchSpan = null;
    for (needles) |n| {
        if (std.mem.indexOfPos(u8, raw, start, n)) |idx| {
            if (best == null or idx < best.?.index) best = .{ .index = idx, .len = n.len };
        }
    }
    return best;
}

/// Parse DeepSeek V4 / V4.1 DSML tool calls (accepts both spaced V4.1 and unspaced V4 tags).
fn parseDsmlFallible(allocator: std.mem.Allocator, req_id: u64, raw: []const u8) !ParsedOutput {
    const invoke_opens = [_][]const u8{ "<｜DSML｜ invoke", "<｜DSML｜invoke" };
    const invoke_closes = [_][]const u8{ "</｜DSML｜ invoke>", "</｜DSML｜invoke>" };
    const param_opens = [_][]const u8{ "<｜DSML｜ parameter", "<｜DSML｜parameter" };
    const param_closes = [_][]const u8{ "</｜DSML｜ parameter>", "</｜DSML｜parameter>" };
    const block_closes = [_][]const u8{ dsml_v41_close, dsml_v4_close };

    const open_hit = findDsmlOpen(raw, 0);
    const inv_first = findAny(raw, 0, &invoke_opens);
    const first_pos = if (open_hit) |oh|
        (if (inv_first) |ih| @min(oh.index, ih.index) else oh.index)
    else
        (if (inv_first) |ih| ih.index else return emptyParsedOutput(allocator, raw));

    const content = try allocator.dupe(u8, raw[0..first_pos]);
    errdefer allocator.free(content);
    var calls = std.ArrayList(ToolCall).empty;
    errdefer freeCalls(allocator, &calls);

    var cursor = first_pos;
    if (open_hit) |oh| {
        if (oh.index == first_pos) cursor += oh.len;
    }

    while (cursor < raw.len) {
        while (cursor < raw.len and isWs(raw[cursor])) cursor += 1;
        if (cursor >= raw.len) break;
        if (matchPrefixAny(raw[cursor..], &block_closes)) |clen| {
            cursor += clen;
            while (cursor < raw.len and isWs(raw[cursor])) cursor += 1;
            if (cursor == raw.len) break;
            if (findDsmlOpen(raw[cursor..], 0)) |next_oh| {
                if (next_oh.index == 0) {
                    cursor += next_oh.len;
                    continue;
                }
            }
            break;
        }
        const inv_len = matchPrefixAny(raw[cursor..], &invoke_opens) orelse return error.InvalidToolCall;
        cursor += inv_len;
        const gt = std.mem.indexOfScalarPos(u8, raw, cursor, '>') orelse return error.InvalidToolCall;
        const fn_name = parseAttrValue(raw[cursor..gt], "name") orelse return error.InvalidToolCall;
        if (!isValidToolName(fn_name)) return error.InvalidToolCall;
        cursor = gt + 1;

        var args_json = std.ArrayList(u8).empty;
        errdefer args_json.deinit(allocator);
        try args_json.append(allocator, '{');
        var first_param = true;
        var saw_close = false;

        while (cursor < raw.len) {
            while (cursor < raw.len and isWs(raw[cursor])) cursor += 1;
            if (matchPrefixAny(raw[cursor..], &invoke_closes)) |clen| {
                cursor += clen;
                saw_close = true;
                break;
            }
            if (matchPrefixAny(raw[cursor..], &block_closes)) |_| {
                saw_close = true;
                break;
            }
            const p_len = matchPrefixAny(raw[cursor..], &param_opens) orelse return error.InvalidToolCall;
            cursor += p_len;
            const p_gt = std.mem.indexOfScalarPos(u8, raw, cursor, '>') orelse return error.InvalidToolCall;
            const attrs = raw[cursor..p_gt];
            const p_name = parseAttrValue(attrs, "name") orelse return error.InvalidToolCall;
            const str_attr = parseAttrValue(attrs, "string");
            const force_string = if (str_attr) |sa| std.mem.eql(u8, sa, "true") else false;
            cursor = p_gt + 1;

            const close_hit = findAny(raw, cursor, &param_closes);
            const next_p = findAny(raw, cursor, &param_opens);
            const val_end = if (close_hit) |ch|
                (if (next_p) |np| @min(ch.index, np.index) else ch.index)
            else
                return error.InvalidToolCall;
            const val = raw[cursor..val_end];
            cursor = if (close_hit != null and val_end == close_hit.?.index) val_end + close_hit.?.len else val_end;

            if (!first_param) try args_json.append(allocator, ',');
            first_param = false;
            try appendJsonString(allocator, &args_json, p_name, false);
            try args_json.append(allocator, ':');
            try appendTypedJsonParam(allocator, &args_json, val, force_string);
        }
        if (!saw_close) return error.InvalidToolCall;
        try args_json.append(allocator, '}');

        const id = try makeToolCallId(allocator, req_id, calls.items.len);
        errdefer allocator.free(id);
        const owned_name = try allocator.dupe(u8, fn_name);
        errdefer allocator.free(owned_name);
        const owned_args = try args_json.toOwnedSlice(allocator);
        errdefer allocator.free(owned_args);
        try calls.append(allocator, .{ .id = id, .name = owned_name, .arguments = owned_args });
    }

    if (calls.items.len == 0) return error.InvalidToolCall;
    return .{ .content = content, .calls = try calls.toOwnedSlice(allocator) };
}

/// Extract `<atem:invoke name="..."><atem:parameter name="...">VALUE</atem:parameter></atem:invoke>`
/// from a Muse Glimmer tool-channel body. Returns `error.InvalidToolCall` if no valid invoke exists.
fn parseAtemBody(allocator: std.mem.Allocator, req_id: u64, body: []const u8, out_calls: *std.ArrayList(ToolCall)) !usize {
    const start_count = out_calls.items.len;
    var cursor: usize = 0;
    while (std.mem.indexOfPos(u8, body, cursor, "<atem:invoke")) |inv_pos| {
        const gt = std.mem.indexOfScalarPos(u8, body, inv_pos + "<atem:invoke".len, '>') orelse return error.InvalidToolCall;
        const fn_name = parseAttrValue(body[inv_pos + "<atem:invoke".len .. gt], "name") orelse return error.InvalidToolCall;
        if (!isValidToolName(fn_name)) return error.InvalidToolCall;
        const inv_close = std.mem.indexOfPos(u8, body, gt + 1, "</atem:invoke>") orelse return error.InvalidToolCall;
        const inv_body = body[gt + 1 .. inv_close];

        var args_json = std.ArrayList(u8).empty;
        errdefer args_json.deinit(allocator);
        try args_json.append(allocator, '{');
        var first_param = true;
        var p_cursor: usize = 0;
        while (std.mem.indexOfPos(u8, inv_body, p_cursor, "<atem:parameter")) |p_pos| {
            const p_gt = std.mem.indexOfScalarPos(u8, inv_body, p_pos + "<atem:parameter".len, '>') orelse return error.InvalidToolCall;
            const p_name = parseAttrValue(inv_body[p_pos + "<atem:parameter".len .. p_gt], "name") orelse return error.InvalidToolCall;
            const p_close = std.mem.indexOfPos(u8, inv_body, p_gt + 1, "</atem:parameter>") orelse return error.InvalidToolCall;
            const p_val = inv_body[p_gt + 1 .. p_close];

            if (!first_param) try args_json.append(allocator, ',');
            first_param = false;
            try appendJsonString(allocator, &args_json, p_name, false);
            try args_json.append(allocator, ':');
            // Mirrors `muse_tool_parser.py` (`_decode_value`): JSON decode when possible, else raw string.
            try appendTypedJsonParam(allocator, &args_json, p_val, false);
            p_cursor = p_close + "</atem:parameter>".len;
        }
        try args_json.append(allocator, '}');

        const id = try makeToolCallId(allocator, req_id, out_calls.items.len);
        errdefer allocator.free(id);
        const owned_name = try allocator.dupe(u8, fn_name);
        errdefer allocator.free(owned_name);
        const owned_args = try args_json.toOwnedSlice(allocator);
        errdefer allocator.free(owned_args);
        try out_calls.append(allocator, .{ .id = id, .name = owned_name, .arguments = owned_args });
        cursor = inv_close + "</atem:invoke>".len;
    }
    const added = out_calls.items.len - start_count;
    if (added == 0) return error.InvalidToolCall;
    return added;
}

/// Carve the raw JSON object/array span for `member_name` (e.g. `"args"`) inside a top-level JSON object,
/// preserving exact token representation. Returns null if absent or malformed.
fn extractJsonMemberRaw(raw: []const u8, member_name: []const u8) ?[]const u8 {
    var i: usize = 0;
    while (i < raw.len and isWs(raw[i])) i += 1;
    if (i >= raw.len or raw[i] != '{') return null;
    i += 1;
    while (i < raw.len) {
        while (i < raw.len and (isWs(raw[i]) or raw[i] == ',')) i += 1;
        if (i >= raw.len or raw[i] == '}') return null;
        if (raw[i] != '"') return null;
        i += 1;
        const key_start = i;
        while (i < raw.len) : (i += 1) {
            if (raw[i] == '\\') {
                i += 1;
                continue;
            }
            if (raw[i] == '"') break;
        }
        if (i >= raw.len) return null;
        const key = raw[key_start..i];
        i += 1;
        while (i < raw.len and isWs(raw[i])) i += 1;
        if (i >= raw.len or raw[i] != ':') return null;
        i += 1;
        while (i < raw.len and isWs(raw[i])) i += 1;
        if (i >= raw.len) return null;

        const val_start = i;
        const val_end = skipJsonValue(raw, i) orelse return null;
        if (std.mem.eql(u8, key, member_name)) return raw[val_start..val_end];
        i = val_end;
    }
    return null;
}

fn skipJsonValue(raw: []const u8, start: usize) ?usize {
    if (start >= raw.len) return null;
    var i = start;
    switch (raw[i]) {
        '"' => {
            i += 1;
            while (i < raw.len) : (i += 1) {
                if (raw[i] == '\\') {
                    i += 1;
                    continue;
                }
                if (raw[i] == '"') return i + 1;
            }
            return null;
        },
        '{', '[' => {
            var depth: usize = 0;
            var in_str = false;
            var esc = false;
            while (i < raw.len) : (i += 1) {
                const c = raw[i];
                if (in_str) {
                    if (esc) {
                        esc = false;
                    } else if (c == '\\') {
                        esc = true;
                    } else if (c == '"') {
                        in_str = false;
                    }
                    continue;
                }
                if (c == '"') {
                    in_str = true;
                } else if (c == '{' or c == '[') {
                    depth += 1;
                } else if (c == '}' or c == ']') {
                    if (depth == 0) return null;
                    depth -= 1;
                    if (depth == 0) return i + 1;
                }
            }
            return null;
        },
        else => {
            while (i < raw.len and !isWs(raw[i]) and raw[i] != ',' and raw[i] != '}' and raw[i] != ']') i += 1;
            return if (i > start) i else null;
        },
    }
}

pub fn parseOutputForTemplate(allocator: std.mem.Allocator, tpl: ChatTemplate, req_id: u64, raw: []const u8) !ParsedOutput {
    return switch (Protocol.fromTemplate(tpl)) {
        .mistral5 => mistral5_tools.parseOutput(allocator, req_id, raw),
        .qwen_xml => parseQwenXmlFallible(allocator, req_id, raw) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => emptyParsedOutput(allocator, raw),
        },
        .dsml => parseDsmlFallible(allocator, req_id, raw) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => emptyParsedOutput(allocator, raw),
        },
        .muse_atem => blk: {
            var calls = std.ArrayList(ToolCall).empty;
            errdefer freeCalls(allocator, &calls);
            const n = parseAtemBody(allocator, req_id, raw, &calls) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => break :blk try emptyParsedOutput(allocator, raw),
            };
            _ = n;
            break :blk .{ .content = try allocator.dupe(u8, ""), .calls = try calls.toOwnedSlice(allocator) };
        },
        .inkling2 => blk: {
            const first = std.mem.indexOf(u8, raw, inkling_content_invoke_json) orelse break :blk try emptyParsedOutput(allocator, raw);
            const content = try allocator.dupe(u8, raw[0..first]);
            errdefer allocator.free(content);
            var calls = std.ArrayList(ToolCall).empty;
            errdefer freeCalls(allocator, &calls);
            const payload = std.mem.trim(u8, raw[first + inkling_content_invoke_json.len ..], " \t\r\n");
            const end_pos = skipJsonValue(payload, 0) orelse break :blk try emptyParsedOutput(allocator, raw);
            const json_slice = payload[0..end_pos];
            var arena = std.heap.ArenaAllocator.init(allocator);
            defer arena.deinit();
            const parsed = std.json.parseFromSlice(std.json.Value, arena.allocator(), json_slice, .{ .parse_numbers = false }) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => break :blk try emptyParsedOutput(allocator, raw),
            };
            if (parsed.value != .object) break :blk try emptyParsedOutput(allocator, raw);
            const name_v = parsed.value.object.get("name") orelse break :blk try emptyParsedOutput(allocator, raw);
            if (name_v != .string or !isValidToolName(name_v.string)) break :blk try emptyParsedOutput(allocator, raw);
            const raw_args = extractJsonMemberRaw(json_slice, "args") orelse "{}";
            const id = try makeToolCallId(allocator, req_id, 0);
            errdefer allocator.free(id);
            const owned_name = try allocator.dupe(u8, name_v.string);
            errdefer allocator.free(owned_name);
            const owned_args = try allocator.dupe(u8, raw_args);
            errdefer allocator.free(owned_args);
            try calls.append(allocator, .{ .id = id, .name = owned_name, .arguments = owned_args });
            break :blk .{ .content = content, .calls = try calls.toOwnedSlice(allocator) };
        },
    };
}

// ---------------------------------------------------------------------------
// Streaming multi-family parser (reasoning + content + buffered tool calls)
// ---------------------------------------------------------------------------

pub const StreamSegments = struct {
    segments: []reasoning.Segment = &.{},

    pub fn deinit(self: *StreamSegments, allocator: std.mem.Allocator) void {
        for (self.segments) |seg| allocator.free(seg.text);
        if (self.segments.len > 0) allocator.free(self.segments);
        self.segments = &.{};
    }
};

fn pushSeg(allocator: std.mem.Allocator, list: *std.ArrayList(reasoning.Segment), kind: reasoning.SegmentKind, text: []const u8) !void {
    if (text.len == 0) return;
    const owned = try allocator.dupe(u8, text);
    errdefer allocator.free(owned);
    try list.append(allocator, .{ .kind = kind, .text = owned });
}

fn partialSuffixLen(text: []const u8, markers: []const []const u8) usize {
    var best: usize = 0;
    for (markers) |m| {
        if (m.len <= 1) continue;
        const max_len = @min(m.len - 1, text.len);
        var len = max_len;
        while (len > 0) : (len -= 1) {
            if (std.mem.eql(u8, text[text.len - len ..], m[0..len])) {
                best = @max(best, len);
                break;
            }
            if (len == 1) break;
        }
    }
    return best;
}

fn compactBuf(buf: *std.ArrayList(u8), consumed: usize) void {
    if (consumed == 0) return;
    const rem = buf.items.len - consumed;
    if (rem > 0) std.mem.copyForwards(u8, buf.items[0..rem], buf.items[consumed..]);
    buf.shrinkRetainingCapacity(rem);
}

const MuseHeader = struct {
    start: usize,
    end: usize,
    recipient: []const u8, // "" for bare `<|message|>`
};

/// Finds the first Muse message header `(?:<|start|>assistant)?[^\S\n]*(?:to=NAME)?<|message|>`
/// starting at `from`. Matches `_MSG_HEADER_RE` in `muse_tool_parser.py`.
fn findMuseHeader(text: []const u8, from: usize) ?MuseHeader {
    const msg_idx = std.mem.indexOfPos(u8, text, from, muse_message) orelse return null;
    var hdr_start = msg_idx;
    var rcpt: []const u8 = "";

    // Optional `to=NAME` right before `<|message|>`
    var p = msg_idx;
    while (p > from and (isIdentChar(text[p - 1]))) p -= 1;
    if (p >= from + 3 and std.mem.eql(u8, text[p - 3 .. p], "to=")) {
        rcpt = text[p..msg_idx];
        hdr_start = p - 3;
        while (hdr_start > from and (text[hdr_start - 1] == ' ' or text[hdr_start - 1] == '\t')) hdr_start -= 1;
    } else {
        while (hdr_start > from and (text[hdr_start - 1] == ' ' or text[hdr_start - 1] == '\t')) hdr_start -= 1;
    }

    // Optional `<|start|>\s*assistant` before `to=` / `<|message|>`
    const assistant = "assistant";
    if (hdr_start >= from + assistant.len and std.mem.eql(u8, text[hdr_start - assistant.len .. hdr_start], assistant)) {
        var s = hdr_start - assistant.len;
        while (s > from and isWs(text[s - 1])) s -= 1;
        if (s >= from + muse_start.len and std.mem.eql(u8, text[s - muse_start.len .. s], muse_start)) {
            hdr_start = s - muse_start.len;
        }
    }
    return .{ .start = hdr_start, .end = msg_idx + muse_message.len, .recipient = rcpt };
}

fn isIdentChar(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or c == '_' or c == '-' or c == '.';
}

/// Trailing ` to=IDENT` that could still grow into a bare message header before `<|message|>`.
fn museOpenTailToLen(text: []const u8) usize {
    var end = text.len;
    while (end > 0 and isIdentChar(text[end - 1])) end -= 1;
    if (end >= 3 and std.mem.eql(u8, text[end - 3 .. end], "to=")) {
        var start = end - 3;
        if (start > 0 and (text[start - 1] == ' ' or text[start - 1] == '\t')) {
            while (start > 0 and (text[start - 1] == ' ' or text[start - 1] == '\t')) start -= 1;
            return text.len - start;
        }
    }
    return 0;
}

const InklingState = enum { header, content, reasoning, tool_json };

pub const NativeStream = struct {
    tpl: ChatTemplate = .inkling2,
    tools_enabled: bool = false,
    /// True when the prompt entered structured framing (`<|message_model|>` for Inkling-2,
    /// `<|start|>assistant` for Muse Glimmer, or `<think>` for DeepSeek/Qwen/LFM3/Mistral).
    structured_active: bool = false,
    pending: std.ArrayList(u8) = .empty,
    /// Buffered tool payload bytes (single-stream tool block for qwen/dsml).
    tool_raw: std.ArrayList(u8) = .empty,
    /// Channel-scoped Muse state.
    muse_channel: enum { wait_header, reasoning, content, tool, drop } = .wait_header,
    muse_tool_body: std.ArrayList(u8) = .empty,
    muse_calls: std.ArrayList(ToolCall) = .empty,
    /// Inkling typed-block state.
    inkling_state: InklingState = .content,
    inkling_calls: std.ArrayList(ToolCall) = .empty,
    inkling_hdr_buf: std.ArrayList(u8) = .empty,
    /// Incremental reasoning/content parser for `mistral5`, `qwen_xml`, and `dsml`.
    rparser: ?reasoning.Parser = null,
    tool_started: bool = false,
    /// Accumulated reasoning for non-streaming callers (or verification).
    reasoning_acc: std.ArrayList(u8) = .empty,
    /// Accumulated content for non-streaming callers.
    content_acc: std.ArrayList(u8) = .empty,
    preserve_all: bool = false,

    pub fn init(allocator: std.mem.Allocator, tpl: ChatTemplate, tools_enabled: bool, prompt_text: []const u8, preserve_all: bool) NativeStream {
        var self = NativeStream{
            .tpl = tpl,
            .tools_enabled = tools_enabled,
            .preserve_all = preserve_all,
        };
        switch (Protocol.fromTemplate(tpl)) {
            .mistral5 => {
                var rp = reasoning.Parser.init(allocator, true);
                rp.tools_enabled = tools_enabled;
                if (std.mem.endsWith(u8, prompt_text, reasoning.think_open)) rp.startInReasoning();
                self.rparser = rp;
                self.structured_active = true;
            },
            .qwen_xml => {
                var rp = reasoning.Parser.initWithMarkers(allocator, true, qwen_think_open, qwen_think_close, qwen_tool_open, &.{});
                rp.tools_enabled = tools_enabled;
                if (std.mem.endsWith(u8, prompt_text, qwen_think_open)) rp.startInReasoning();
                self.rparser = rp;
                self.structured_active = true;
            },
            .dsml => {
                var rp = reasoning.Parser.initWithMarkers(
                    allocator,
                    true,
                    qwen_think_open,
                    qwen_think_close,
                    dsml_v41_open,
                    &.{ dsml_v4_open, dsml_alt_toolcalls, dsml_alt_tool },
                );
                rp.tools_enabled = tools_enabled;
                if (std.mem.endsWith(u8, prompt_text, qwen_think_open)) rp.startInReasoning();
                self.rparser = rp;
                self.structured_active = true;
            },
            .muse_atem => {
                self.structured_active = tools_enabled or std.mem.endsWith(u8, prompt_text, "<|start|>assistant");
                self.muse_channel = if (self.structured_active) .wait_header else .content;
            },
            .inkling2 => {
                self.structured_active = tools_enabled or std.mem.endsWith(u8, prompt_text, inkling_msg_model);
                self.inkling_state = if (self.structured_active) .header else .content;
            },
        }
        return self;
    }

    pub fn deinit(self: *NativeStream, allocator: std.mem.Allocator) void {
        self.pending.deinit(allocator);
        self.tool_raw.deinit(allocator);
        self.muse_tool_body.deinit(allocator);
        freeCalls(allocator, &self.muse_calls);
        freeCalls(allocator, &self.inkling_calls);
        self.inkling_hdr_buf.deinit(allocator);
        if (self.rparser) |*rp| rp.deinit();
        self.reasoning_acc.deinit(allocator);
        self.content_acc.deinit(allocator);
    }

    fn recordSegments(self: *NativeStream, allocator: std.mem.Allocator, segs: []const reasoning.Segment) !void {
        if (!self.preserve_all) return;
        for (segs) |s| {
            switch (s.kind) {
                .reasoning => try self.reasoning_acc.appendSlice(allocator, s.text),
                .content => try self.content_acc.appendSlice(allocator, s.text),
            }
        }
    }

    fn pushLinear(self: *NativeStream, allocator: std.mem.Allocator, piece: []const u8, final: bool, req_id: u64) !StreamSegments {
        _ = req_id;
        var out = std.ArrayList(reasoning.Segment).empty;
        errdefer {
            for (out.items) |s| allocator.free(s.text);
            out.deinit(allocator);
        }
        if (self.rparser) |*rp| {
            var res = if (final) try rp.finish() else try rp.push(piece);
            defer res.deinit(allocator);
            for (res.segments) |seg| {
                if (seg.kind == .reasoning) {
                    try pushSeg(allocator, &out, .reasoning, seg.text);
                } else {
                    if (!self.tool_started and self.tools_enabled) {
                        var is_opener = std.mem.eql(u8, seg.text, rp.tool_open_marker);
                        if (!is_opener) {
                            for (rp.extra_tool_markers) |em| {
                                if (std.mem.eql(u8, seg.text, em)) {
                                    is_opener = true;
                                    break;
                                }
                            }
                        }
                        if (is_opener) self.tool_started = true;
                    }
                    if (self.tool_started) {
                        try self.tool_raw.appendSlice(allocator, seg.text);
                    } else {
                        try pushSeg(allocator, &out, .content, seg.text);
                    }
                }
            }
        }
        try self.recordSegments(allocator, out.items);
        return .{ .segments = try out.toOwnedSlice(allocator) };
    }

    fn flushMuseTool(self: *NativeStream, allocator: std.mem.Allocator, req_id: u64, out: *std.ArrayList(reasoning.Segment)) !void {
        if (self.muse_tool_body.items.len == 0) return;
        defer self.muse_tool_body.clearRetainingCapacity();
        if (!self.tools_enabled) {
            try pushSeg(allocator, out, .content, self.muse_tool_body.items);
            return;
        }
        _ = parseAtemBody(allocator, req_id, self.muse_tool_body.items, &self.muse_calls) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                // Malformed tool-channel body falls back to visible content.
                try pushSeg(allocator, out, .content, self.muse_tool_body.items);
            },
        };
    }

    fn pushMuse(self: *NativeStream, allocator: std.mem.Allocator, piece: []const u8, final: bool, req_id: u64) !StreamSegments {
        const markers = [_][]const u8{ muse_eom, muse_eot, muse_start, muse_message };
        var out = std.ArrayList(reasoning.Segment).empty;
        errdefer {
            for (out.items) |s| allocator.free(s.text);
            out.deinit(allocator);
        }
        try self.pending.appendSlice(allocator, piece);

        var consumed: usize = 0;
        while (consumed < self.pending.items.len) {
            const rem = self.pending.items[consumed..];
            if (self.muse_channel == .wait_header) {
                if (findMuseHeader(rem, 0)) |hdr| {
                    // Any plain text before the header is emitted only if we never saw a tool channel
                    // and it isn't just whitespace.
                    const before = std.mem.trim(u8, rem[0..hdr.start], " \t\r\n");
                    if (before.len > 0) try pushSeg(allocator, &out, .content, rem[0..hdr.start]);
                    consumed += hdr.end;
                    if (hdr.recipient.len == 0 or std.mem.eql(u8, hdr.recipient, "self")) {
                        self.muse_channel = .reasoning;
                    } else if (std.mem.eql(u8, hdr.recipient, "user") or std.mem.eql(u8, hdr.recipient, "commentary")) {
                        self.muse_channel = .content;
                    } else if (std.mem.eql(u8, hdr.recipient, "developer")) {
                        self.muse_channel = .drop;
                    } else {
                        self.muse_channel = .tool;
                    }
                    continue;
                }
                if (final) {
                    const tail = std.mem.trim(u8, rem, " \t\r\n");
                    if (tail.len > 0) try pushSeg(allocator, &out, .content, rem);
                    consumed = self.pending.items.len;
                }
                break;
            }

            // Inside a message body: stop at <|eom|>, <|eot|>, or a new `<|start|>` / bare header.
            const eom_idx = std.mem.indexOf(u8, rem, muse_eom);
            const eot_idx = std.mem.indexOf(u8, rem, muse_eot);
            const start_idx = std.mem.indexOf(u8, rem, muse_start);
            var end_pos: ?usize = null;
            var end_len: usize = 0;
            var closed = false;
            if (eom_idx) |i| {
                end_pos = i;
                end_len = muse_eom.len;
                closed = true;
            }
            if (eot_idx) |i| {
                if (end_pos == null or i < end_pos.?) {
                    end_pos = i;
                    end_len = muse_eot.len;
                    closed = true;
                }
            }
            if (start_idx) |i| {
                if (end_pos == null or i < end_pos.?) {
                    end_pos = i;
                    end_len = 0;
                    closed = false;
                }
            }

            if (end_pos) |ep| {
                const body = rem[0..ep];
                switch (self.muse_channel) {
                    .reasoning => try pushSeg(allocator, &out, .reasoning, body),
                    .content => try pushSeg(allocator, &out, .content, body),
                    .tool => {
                        try self.muse_tool_body.appendSlice(allocator, body);
                        try self.flushMuseTool(allocator, req_id, &out);
                    },
                    .drop, .wait_header => {},
                }
                consumed += ep + end_len;
                self.muse_channel = if (closed and self.structured_active) .wait_header else if (!closed) .wait_header else .content;
                continue;
            }

            const hold = if (final) 0 else @max(partialSuffixLen(rem, &markers), museOpenTailToLen(rem));
            const safe = rem.len - hold;
            if (safe > 0) {
                switch (self.muse_channel) {
                    .reasoning => try pushSeg(allocator, &out, .reasoning, rem[0..safe]),
                    .content => try pushSeg(allocator, &out, .content, rem[0..safe]),
                    .tool => try self.muse_tool_body.appendSlice(allocator, rem[0..safe]),
                    .drop, .wait_header => {},
                }
                consumed += safe;
            }
            if (final and self.muse_channel == .tool) {
                try self.flushMuseTool(allocator, req_id, &out);
            }
            break;
        }
        compactBuf(&self.pending, consumed);
        try self.recordSegments(allocator, out.items);
        return .{ .segments = try out.toOwnedSlice(allocator) };
    }

    fn flushInklingTool(self: *NativeStream, allocator: std.mem.Allocator, req_id: u64, payload: []const u8, out: *std.ArrayList(reasoning.Segment)) !void {
        const trimmed = std.mem.trim(u8, payload, " \t\r\n");
        if (trimmed.len == 0) return;
        if (!self.tools_enabled) {
            try pushSeg(allocator, out, .content, payload);
            return;
        }
        const json_end = skipJsonValue(trimmed, 0) orelse {
            try pushSeg(allocator, out, .content, payload);
            return;
        };
        const json_slice = trimmed[0..json_end];
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const parsed = std.json.parseFromSlice(std.json.Value, arena.allocator(), json_slice, .{ .parse_numbers = false }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                try pushSeg(allocator, out, .content, payload);
                return;
            },
        };
        if (parsed.value != .object) {
            try pushSeg(allocator, out, .content, payload);
            return;
        }
        const name_v = parsed.value.object.get("name") orelse {
            try pushSeg(allocator, out, .content, payload);
            return;
        };
        if (name_v != .string or !isValidToolName(name_v.string)) {
            try pushSeg(allocator, out, .content, payload);
            return;
        }
        const raw_args = extractJsonMemberRaw(json_slice, "args") orelse "{}";
        const id = try makeToolCallId(allocator, req_id, self.inkling_calls.items.len);
        errdefer allocator.free(id);
        const owned_name = try allocator.dupe(u8, name_v.string);
        errdefer allocator.free(owned_name);
        const owned_args = try allocator.dupe(u8, raw_args);
        errdefer allocator.free(owned_args);
        try self.inkling_calls.append(allocator, .{ .id = id, .name = owned_name, .arguments = owned_args });
    }

    fn pushInkling(self: *NativeStream, allocator: std.mem.Allocator, piece: []const u8, final: bool, req_id: u64) !StreamSegments {
        const markers = [_][]const u8{
            inkling_msg_model,
            inkling_content_text,
            inkling_content_thinking,
            inkling_content_invoke_json,
            inkling_content_invoke_text,
            inkling_content_tool_error,
            inkling_end_sampling,
            inkling_end_message,
        };
        var out = std.ArrayList(reasoning.Segment).empty;
        errdefer {
            for (out.items) |s| allocator.free(s.text);
            out.deinit(allocator);
        }
        try self.pending.appendSlice(allocator, piece);

        var consumed: usize = 0;
        while (consumed < self.pending.items.len) {
            const rem = self.pending.items[consumed..];

            if (self.inkling_state == .tool_json) {
                // Respect JSON string/brace nesting so a literal `<|end_message|>` inside
                // a JSON string argument does not prematurely terminate the call.
                const trim_start = blk: {
                    var k: usize = 0;
                    while (k < rem.len and isWs(rem[k])) k += 1;
                    break :blk k;
                };
                if (trim_start < rem.len and rem[trim_start] == '{') {
                    if (skipJsonValue(rem, trim_start)) |json_end| {
                        const after = rem[json_end..];
                        const close_hit = findAny(after, 0, &.{ inkling_end_message, inkling_end_sampling });
                        if (close_hit) |ch| {
                            try self.flushInklingTool(allocator, req_id, rem[trim_start..json_end], &out);
                            consumed += json_end + ch.index + ch.len;
                            self.inkling_state = .content;
                            continue;
                        }
                        if (final) {
                            try self.flushInklingTool(allocator, req_id, rem[trim_start..json_end], &out);
                            consumed = self.pending.items.len;
                            break;
                        }
                        // Wait for closing `<|end_message|>`.
                        break;
                    } else if (!final) {
                        // Incomplete JSON object; wait for more bytes.
                        break;
                    } else {
                        // Malformed truncated JSON object -> emit as content.
                        try pushSeg(allocator, &out, .content, rem);
                        consumed = self.pending.items.len;
                        break;
                    }
                }
                if (findAny(rem, 0, &.{ inkling_end_message, inkling_end_sampling })) |ch| {
                    try self.flushInklingTool(allocator, req_id, rem[0..ch.index], &out);
                    consumed += ch.index + ch.len;
                    self.inkling_state = .content;
                    continue;
                }
                if (final) {
                    try self.flushInklingTool(allocator, req_id, rem, &out);
                    consumed = self.pending.items.len;
                }
                break;
            }

            if (findAny(rem, 0, &markers)) |hit| {
                const before = rem[0..hit.index];
                const tok = rem[hit.index .. hit.index + hit.len];
                switch (self.inkling_state) {
                    .header => try self.inkling_hdr_buf.appendSlice(allocator, before),
                    .content => try pushSeg(allocator, &out, .content, before),
                    .reasoning => try pushSeg(allocator, &out, .reasoning, before),
                    .tool_json => unreachable,
                }
                consumed += hit.index + hit.len;

                if (std.mem.eql(u8, tok, inkling_msg_model)) {
                    self.inkling_hdr_buf.clearRetainingCapacity();
                    self.inkling_state = .header;
                } else if (std.mem.eql(u8, tok, inkling_content_thinking)) {
                    self.inkling_hdr_buf.clearRetainingCapacity();
                    self.inkling_state = .reasoning;
                } else if (std.mem.eql(u8, tok, inkling_content_text) or
                    std.mem.eql(u8, tok, inkling_content_invoke_text) or
                    std.mem.eql(u8, tok, inkling_content_tool_error))
                {
                    self.inkling_hdr_buf.clearRetainingCapacity();
                    self.inkling_state = .content;
                } else if (std.mem.eql(u8, tok, inkling_content_invoke_json)) {
                    self.inkling_hdr_buf.clearRetainingCapacity();
                    self.inkling_state = .tool_json;
                } else {
                    // `<|end_message|>` or `<|content_model_end_sampling|>`
                    if (self.inkling_state == .header and self.inkling_hdr_buf.items.len > 0) {
                        // Matches vllm/parser/inkling.py: (MESSAGE_HEADER, end) -> TEXT_CHUNK
                        try pushSeg(allocator, &out, .content, self.inkling_hdr_buf.items);
                    }
                    self.inkling_hdr_buf.clearRetainingCapacity();
                    self.inkling_state = .content;
                }
                continue;
            }

            const hold = if (final) 0 else partialSuffixLen(rem, &markers);
            const safe = rem.len - hold;
            if (safe > 0) {
                switch (self.inkling_state) {
                    .header => try self.inkling_hdr_buf.appendSlice(allocator, rem[0..safe]),
                    .content => try pushSeg(allocator, &out, .content, rem[0..safe]),
                    .reasoning => try pushSeg(allocator, &out, .reasoning, rem[0..safe]),
                    .tool_json => unreachable,
                }
                consumed += safe;
            }
            if (final and self.inkling_state == .header and self.inkling_hdr_buf.items.len > 0) {
                try pushSeg(allocator, &out, .content, self.inkling_hdr_buf.items);
                self.inkling_hdr_buf.clearRetainingCapacity();
            }
            break;
        }
        compactBuf(&self.pending, consumed);
        try self.recordSegments(allocator, out.items);
        return .{ .segments = try out.toOwnedSlice(allocator) };
    }

    pub fn push(self: *NativeStream, allocator: std.mem.Allocator, req_id: u64, piece: []const u8) !StreamSegments {
        return switch (Protocol.fromTemplate(self.tpl)) {
            .mistral5, .qwen_xml, .dsml => self.pushLinear(allocator, piece, false, req_id),
            .muse_atem => self.pushMuse(allocator, piece, false, req_id),
            .inkling2 => self.pushInkling(allocator, piece, false, req_id),
        };
    }

    /// Finalizes the stream: flushes any pending text/reasoning segments and parses buffered tool calls.
    /// Ownership of returned `calls` transfers to caller (via `ParsedOutput`).
    pub fn finish(self: *NativeStream, allocator: std.mem.Allocator, req_id: u64) !struct {
        segments: StreamSegments,
        calls: []ToolCall,
    } {
        var segs = switch (Protocol.fromTemplate(self.tpl)) {
            .mistral5, .qwen_xml, .dsml => try self.pushLinear(allocator, "", true, req_id),
            .muse_atem => try self.pushMuse(allocator, "", true, req_id),
            .inkling2 => try self.pushInkling(allocator, "", true, req_id),
        };
        errdefer segs.deinit(allocator);

        var out_calls: []ToolCall = try allocator.alloc(ToolCall, 0);
        errdefer allocator.free(out_calls);

        switch (Protocol.fromTemplate(self.tpl)) {
            .mistral5, .qwen_xml, .dsml => {
                if (self.tool_raw.items.len > 0) {
                    var parsed = try parseOutputForTemplate(allocator, self.tpl, req_id, self.tool_raw.items);
                    if (self.tools_enabled and parsed.calls.len > 0) {
                        allocator.free(out_calls);
                        out_calls = parsed.calls;
                        parsed.calls = &.{};
                        // Any text before the marker (rare when marker starts immediately).
                        if (parsed.content.len > 0) {
                            var combined = std.ArrayList(reasoning.Segment).empty;
                            errdefer {
                                for (combined.items) |s| allocator.free(s.text);
                                combined.deinit(allocator);
                            }
                            try combined.appendSlice(allocator, segs.segments);
                            allocator.free(segs.segments);
                            segs.segments = &.{};
                            try pushSeg(allocator, &combined, .content, parsed.content);
                            if (self.preserve_all) try self.content_acc.appendSlice(allocator, parsed.content);
                            segs.segments = try combined.toOwnedSlice(allocator);
                        }
                        allocator.free(parsed.content);
                    } else {
                        // Malformed tool payload fallback: release raw buffered bytes as content!
                        parsed.deinit(allocator);
                        var combined = std.ArrayList(reasoning.Segment).empty;
                        errdefer {
                            for (combined.items) |s| allocator.free(s.text);
                            combined.deinit(allocator);
                        }
                        try combined.appendSlice(allocator, segs.segments);
                        allocator.free(segs.segments);
                        segs.segments = &.{};
                        try pushSeg(allocator, &combined, .content, self.tool_raw.items);
                        if (self.preserve_all) try self.content_acc.appendSlice(allocator, self.tool_raw.items);
                        segs.segments = try combined.toOwnedSlice(allocator);
                    }
                    self.tool_raw.clearRetainingCapacity();
                }
            },
            .muse_atem => {
                if (self.muse_calls.items.len > 0) {
                    allocator.free(out_calls);
                    out_calls = try self.muse_calls.toOwnedSlice(allocator);
                }
            },
            .inkling2 => {
                if (self.inkling_calls.items.len > 0) {
                    allocator.free(out_calls);
                    out_calls = try self.inkling_calls.toOwnedSlice(allocator);
                }
            },
        }
        return .{ .segments = segs, .calls = out_calls };
    }
};

// ---------------------------------------------------------------------------
// Unit tests covering all 6 model families
// ---------------------------------------------------------------------------

fn runChunked(
    allocator: std.mem.Allocator,
    tpl: ChatTemplate,
    tools_enabled: bool,
    prompt_text: []const u8,
    full_output: []const u8,
    chunk_size: usize,
) !struct { reasoning: []u8, content: []u8, calls: []ToolCall } {
    var st = NativeStream.init(allocator, tpl, tools_enabled, prompt_text, false);
    defer st.deinit(allocator);

    var r_acc = std.ArrayList(u8).empty;
    errdefer r_acc.deinit(allocator);
    var c_acc = std.ArrayList(u8).empty;
    errdefer c_acc.deinit(allocator);

    var pos: usize = 0;
    while (pos < full_output.len) {
        const end = @min(pos + chunk_size, full_output.len);
        var segs = try st.push(allocator, 42, full_output[pos..end]);
        defer segs.deinit(allocator);
        for (segs.segments) |s| switch (s.kind) {
            .reasoning => try r_acc.appendSlice(allocator, s.text),
            .content => try c_acc.appendSlice(allocator, s.text),
        };
        pos = end;
    }
    var fin = try st.finish(allocator, 42);
    defer fin.segments.deinit(allocator);
    for (fin.segments.segments) |s| switch (s.kind) {
        .reasoning => try r_acc.appendSlice(allocator, s.text),
        .content => try c_acc.appendSlice(allocator, s.text),
    };
    return .{
        .reasoning = try r_acc.toOwnedSlice(allocator),
        .content = try c_acc.toOwnedSlice(allocator),
        .calls = fin.calls,
    };
}

fn freeChunked(allocator: std.mem.Allocator, res: anytype) void {
    allocator.free(res.reasoning);
    allocator.free(res.content);
    for (res.calls) |*c| c.deinit(allocator);
    allocator.free(res.calls);
}

test "tool_calls: Qwen4 (chatml) and LFM3 chunk-boundary streaming, multi-tool, reasoning, malformed fallback" {
    const allocator = std.testing.allocator;
    const sample =
        "<think>need shell</think>Running.\n" ++
        "<tool_call>\n<function=bash>\n<parameter=command>\necho hi\n</parameter>\n</function>\n</tool_call>\n" ++
        "<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.zig\n</parameter>\n<parameter=limit>\n10\n</parameter>\n</function>\n</tool_call>";

    for ([_]usize{ 1, 3, 7, sample.len }) |cs| {
        const res = try runChunked(allocator, .chatml, true, "<|im_start|>assistant\n", sample, cs);
        defer freeChunked(allocator, res);
        try std.testing.expectEqualStrings("need shell", res.reasoning);
        try std.testing.expectEqualStrings("Running.\n", res.content);
        try std.testing.expectEqual(@as(usize, 2), res.calls.len);
        try std.testing.expectEqualStrings("bash", res.calls[0].name);
        try std.testing.expectEqualStrings("{\"command\":\"echo hi\"}", res.calls[0].arguments);
        try std.testing.expectEqualStrings("read_file", res.calls[1].name);
        try std.testing.expectEqualStrings("{\"path\":\"src/main.zig\",\"limit\":\"10\"}", res.calls[1].arguments);
    }

    // LFM3 with malformed tool payload falls back to raw content without dropping bytes.
    const bad = "<tool_call><function=bash>BROKEN";
    const bad_res = try runChunked(allocator, .lfm3, true, "<|im_start|>assistant\n<think></think>", bad, 2);
    defer freeChunked(allocator, bad_res);
    try std.testing.expectEqual(@as(usize, 0), bad_res.calls.len);
    try std.testing.expectEqualStrings(bad, bad_res.content);
}

test "tool_calls: DeepSeek-V4.1 spaced & unspaced DSML, typed params, parallel invoke, implicit think close" {
    const allocator = std.testing.allocator;
    const sample_v41 =
        "plan first" ++
        "<｜DSML｜ calls>\n" ++
        "<｜DSML｜ invoke name=\"bash\">\n" ++
        "<｜DSML｜ parameter name=\"command\" string=\"true\">42</｜DSML｜ parameter>\n" ++
        "<｜DSML｜ parameter name=\"timeout\" string=\"false\">30</｜DSML｜ parameter>\n" ++
        "</｜DSML｜ invoke>\n" ++
        "<｜DSML｜ invoke name=\"ls\">\n" ++
        "<｜DSML｜ parameter name=\"all\" string=\"false\">true</｜DSML｜ parameter>\n" ++
        "</｜DSML｜ invoke>\n" ++
        "</｜DSML｜ calls>";

    for ([_]usize{ 1, 5, 11, sample_v41.len }) |cs| {
        const res = try runChunked(allocator, .deepseek41, true, "<｜Assistant｜><think>", sample_v41, cs);
        defer freeChunked(allocator, res);
        try std.testing.expectEqualStrings("plan first", res.reasoning);
        try std.testing.expectEqualStrings("", res.content);
        try std.testing.expectEqual(@as(usize, 2), res.calls.len);
        try std.testing.expectEqualStrings("bash", res.calls[0].name);
        try std.testing.expectEqualStrings("{\"command\":\"42\",\"timeout\":30}", res.calls[0].arguments);
        try std.testing.expectEqualStrings("ls", res.calls[1].name);
        try std.testing.expectEqualStrings("{\"all\":true}", res.calls[1].arguments);
    }

    // Unspaced V4 syntax works identically.
    const sample_v4 =
        "<think>ok</think><｜DSML｜tool_calls><｜DSML｜invoke name=\"bash\">" ++
        "<｜DSML｜parameter name=\"cmd\" string=\"true\">pwd</｜DSML｜parameter>" ++
        "</｜DSML｜invoke></｜DSML｜tool_calls>";
    const res_v4 = try runChunked(allocator, .deepseek41, true, "<｜Assistant｜>", sample_v4, 4);
    defer freeChunked(allocator, res_v4);
    try std.testing.expectEqualStrings("ok", res_v4.reasoning);
    try std.testing.expectEqual(@as(usize, 1), res_v4.calls.len);
    try std.testing.expectEqualStrings("{\"cmd\":\"pwd\"}", res_v4.calls[0].arguments);

    // Malformed DSML falls back to raw content.
    const bad = "<｜DSML｜ calls><｜DSML｜ invoke name=\"bash\">unclosed";
    const bad_res = try runChunked(allocator, .deepseek41, true, "<｜Assistant｜>", bad, 6);
    defer freeChunked(allocator, bad_res);
    try std.testing.expectEqual(@as(usize, 0), bad_res.calls.len);
    try std.testing.expectEqualStrings(bad, bad_res.content);
}

test "tool_calls: Muse Glimmer ATEM channel scoping ignores echoed invokes in self/user channels" {
    const allocator = std.testing.allocator;
    const sample =
        " to=self<|message|>Thinking about <atem:invoke name=\"fake\"><atem:parameter name=\"x\">1</atem:parameter></atem:invoke><|eom|>" ++
        "<|start|>assistant to=developer<|message|>drop me<|eom|>" ++
        "<|start|>assistant to=commentary<|message|>Running bash.<|eom|>" ++
        "<|start|>assistant to=bash<|message|><atem:function_calls>\n<atem:invoke name=\"bash\">\n" ++
        "<atem:parameter name=\"command\">uname -a</atem:parameter>\n" ++
        "<atem:parameter name=\"retries\">3</atem:parameter>\n" ++
        "</atem:invoke>\n</atem:function_calls><|eom|>" ++
        "<|start|>assistant to=user<|message|>Done (example <atem:invoke name=\"fake2\"/>).<|eot|>";

    for ([_]usize{ 1, 4, 9, sample.len }) |cs| {
        const res = try runChunked(allocator, .muse_glimmer, true, "<|start|>assistant", sample, cs);
        defer freeChunked(allocator, res);
        try std.testing.expect(std.mem.indexOf(u8, res.reasoning, "Thinking about <atem:invoke name=\"fake\">") != null);
        try std.testing.expect(std.mem.indexOf(u8, res.content, "drop me") == null);
        try std.testing.expectEqualStrings("Running bash.Done (example <atem:invoke name=\"fake2\"/>).", res.content);
        try std.testing.expectEqual(@as(usize, 1), res.calls.len);
        try std.testing.expectEqualStrings("bash", res.calls[0].name);
        try std.testing.expectEqualStrings("{\"command\":\"uname -a\",\"retries\":3}", res.calls[0].arguments);
    }

    // Malformed tool-channel body falls back to content.
    const bad = " to=bash<|message|>not valid atem<|eot|>";
    const bad_res = try runChunked(allocator, .muse_glimmer, true, "<|start|>assistant", bad, 3);
    defer freeChunked(allocator, bad_res);
    try std.testing.expectEqual(@as(usize, 0), bad_res.calls.len);
    try std.testing.expectEqualStrings("not valid atem", bad_res.content);
}

test "tool_calls: Inkling-2 typed blocks, literal end_message inside JSON string, multi-block, malformed fallback" {
    const allocator = std.testing.allocator;
    const sample =
        "<|content_thinking|>weigh options<|end_message|>" ++
        "<|message_model|><|content_text|>Running it.<|end_message|>" ++
        "<|message_model|>bash<|content_invoke_tool_json|>{\"args\":{\"command\":\"echo '<|end_message|>'\",\"n\":2},\"name\":\"bash\"}<|end_message|>" ++
        "<|content_model_end_sampling|>";

    for ([_]usize{ 1, 3, 13, sample.len }) |cs| {
        const res = try runChunked(allocator, .inkling2, true, "<|message_model|>", sample, cs);
        defer freeChunked(allocator, res);
        try std.testing.expectEqualStrings("weigh options", res.reasoning);
        try std.testing.expectEqualStrings("Running it.", res.content);
        try std.testing.expectEqual(@as(usize, 1), res.calls.len);
        try std.testing.expectEqualStrings("bash", res.calls[0].name);
        try std.testing.expectEqualStrings("{\"command\":\"echo '<|end_message|>'\",\"n\":2}", res.calls[0].arguments);
    }

    // Malformed tool JSON falls back to content.
    const bad = "bash<|content_invoke_tool_json|>{broken<|end_message|>";
    const bad_res = try runChunked(allocator, .inkling2, true, "<|message_model|>", bad, 5);
    defer freeChunked(allocator, bad_res);
    try std.testing.expectEqual(@as(usize, 0), bad_res.calls.len);
    try std.testing.expect(std.mem.indexOf(u8, bad_res.content, "{broken") != null);
}

test "tool_calls: Mistral-5 delegates cleanly and preserves literal marker-like JSON" {
    const allocator = std.testing.allocator;
    const sample = "[THINK]check[/THINK]Hi[TOOL_CALLS]bash[ARGS]{\"command\":\"echo [THINK]\"}";
    for ([_]usize{ 1, 4, sample.len }) |cs| {
        const res = try runChunked(allocator, .mistral5, true, "[INST]go[/INST]", sample, cs);
        defer freeChunked(allocator, res);
        try std.testing.expectEqualStrings("check", res.reasoning);
        try std.testing.expectEqualStrings("Hi", res.content);
        try std.testing.expectEqual(@as(usize, 1), res.calls.len);
        try std.testing.expectEqualStrings("bash", res.calls[0].name);
        try std.testing.expectEqualStrings("{\"command\":\"echo [THINK]\"}", res.calls[0].arguments);
    }
}

test "tool_calls: history formatting matches verified real templates across all 6 families" {
    const allocator = std.testing.allocator;
    const doc = try std.json.parseFromSlice(
        std.json.Value,
        allocator,
        \\{"tools":[{"type":"function","function":{"name":"bash","description":"Run <sh>","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}}],"calls":[{"id":"c1","type":"function","function":{"name":"bash","arguments":"{\"command\":\"ls -la\"}"}}]}
    ,
        .{ .parse_numbers = false },
    );
    defer doc.deinit();
    const tools_v = doc.value.object.get("tools").?;
    const calls_v = doc.value.object.get("calls").?;

    var out = std.ArrayList(u8).empty;
    defer out.deinit(allocator);

    // Inkling-2: sorted keys + HTML-safe `<`/`>` escaping + `args` key.
    try appendToolsDeclaration(allocator, &out, .inkling2, tools_v, null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"Run \\u003csh\\u003e\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "<|content_text|>") == null);
    // Inkling-2 appends tool_choice_hint as its own typed system block.
    out.clearRetainingCapacity();
    try appendToolsDeclaration(allocator, &out, .inkling2, tools_v, "You must call the tool \"bash\".");
    try std.testing.expect(std.mem.endsWith(u8, out.items, "<|message_system|><|content_text|>You must call the tool \"bash\".<|end_message|>"));
    out.clearRetainingCapacity();
    try appendToolCallHistory(allocator, &out, .inkling2, calls_v);
    try std.testing.expectEqualStrings("<|message_model|>bash<|content_invoke_tool_json|>{\"args\":{\"command\":\"ls -la\"},\"name\":\"bash\"}<|end_message|>", out.items);

    // DeepSeek-V4.1 spaced DSML.
    out.clearRetainingCapacity();
    try appendToolCallHistory(allocator, &out, .deepseek41, calls_v);
    try std.testing.expectEqualStrings("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"bash\">\n<｜DSML｜ parameter name=\"command\" string=\"true\">ls -la</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>", out.items);

    // Muse Glimmer ATEM.
    out.clearRetainingCapacity();
    try appendToolCallHistory(allocator, &out, .muse_glimmer, calls_v);
    try std.testing.expectEqualStrings("<|start|>assistant to=bash<|message|><atem:function_calls>\n<atem:invoke name=\"bash\">\n<atem:parameter name=\"command\">ls -la</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>", out.items);

    // LFM3 / ChatML XML.
    out.clearRetainingCapacity();
    try appendToolCallHistory(allocator, &out, .lfm3, calls_v);
    try std.testing.expectEqualStrings("<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call>", out.items);
}
