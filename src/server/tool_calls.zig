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
const recovery = @import("tool_json_recovery.zig");

pub const ChatTemplate = model_config.ChatTemplateKind;
pub const ToolCall = mistral5_tools.ToolCall;
pub const ParsedOutput = mistral5_tools.ParsedOutput;
pub const appendJsonValue = recovery.appendJsonValue;

pub const Protocol = enum {
    mistral5,
    qwen_xml,
    dsml,
    muse_atem,
    inkling2,
    hy41,

    pub fn fromTemplate(tpl: ChatTemplate) Protocol {
        return switch (tpl) {
            .mistral5 => .mistral5,
            .chatml, .qwen4, .lfm3 => .qwen_xml,
            .deepseek41 => .dsml,
            .muse_glimmer => .muse_atem,
            .inkling2 => .inkling2,
            .hy41 => .hy41,
        };
    }
};

// Verified against `tencent/Hy4.1-flash-INT4` `chat_template.jinja` and `tokenizer.json`.
pub const hy_start = "<｜hy_start:opensource｜>"; // id 120000
pub const hy_middle = "<｜hy_middle:opensource｜>"; // id 120001
pub const hy_pad = "<｜hy_pad:opensource｜>"; // id 120002
pub const hy_end = "<｜hy_end:opensource｜>"; // id 120025
pub const hy_think_open = "<think:opensource>"; // id 120029
pub const hy_think_close = "</think:opensource>"; // id 120030
pub const hy_toolcall_open = "<tool_call:opensource>"; // id 120033
pub const hy_toolcall_close = "</tool_call:opensource>"; // id 120034
pub const hy_toolcalls_open = "<tool_calls:opensource>"; // id 120035
pub const hy_toolcalls_close = "</tool_calls:opensource>"; // id 120036
pub const hy_toolresponse_open = "<tool_response:opensource>"; // id 120037
pub const hy_toolresponse_close = "</tool_response:opensource>"; // id 120038
pub const hy_reasoning_mode = "<｜reasoning_mode:opensource｜>"; // id 120039
pub const hy_argkey_open = "<arg_key:opensource>"; // id 120040
pub const hy_argkey_close = "</arg_key:opensource>"; // id 120041
pub const hy_argvalue_open = "<arg_value:opensource>"; // id 120042
pub const hy_argvalue_close = "</arg_value:opensource>"; // id 120043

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
        .chatml, .qwen4, .lfm3 => std.mem.eql(u8, raw, qwen_think_open) or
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
        .hy41 => std.mem.eql(u8, raw, hy_think_open) or
            std.mem.eql(u8, raw, hy_think_close) or
            std.mem.eql(u8, raw, hy_toolcalls_open) or
            std.mem.eql(u8, raw, hy_toolcalls_close) or
            std.mem.eql(u8, raw, hy_toolcall_open) or
            std.mem.eql(u8, raw, hy_toolcall_close) or
            std.mem.eql(u8, raw, hy_argkey_open) or
            std.mem.eql(u8, raw, hy_argkey_close) or
            std.mem.eql(u8, raw, hy_argvalue_open) or
            std.mem.eql(u8, raw, hy_argvalue_close),
    };
}

pub fn makeToolCallId(allocator: std.mem.Allocator, req_id: u64, index: usize) ![]u8 {
    return recovery.makeToolCallId(allocator, req_id, index, .generic);
}

const isWs = recovery.isJsonWhitespace;
const isValidToolName = recovery.isValidToolName;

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
const appendJsonString = recovery.appendJsonString;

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
        try recovery.appendJsonStringMode(allocator, out, def.name, .control_introducers);
        try out.appendSlice(allocator, ",\"description\":");
        try recovery.appendJsonStringMode(allocator, out, def.description, .control_introducers);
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
        .qwen4 => {
            // Verbatim match to Qwen4's official `chat_template.jinja` `render_tools(tools)`.
            try out.appendSlice(
                allocator,
                "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
            );
            for (tools.array.items) |t| {
                const def = try extractToolDef(t);
                try out.appendSlice(allocator, "{\"type\":\"function\",\"function\":");
                try appendToolDefJson(allocator, out, def, false, false, true);
                try out.appendSlice(allocator, "}\n");
            }
            try out.appendSlice(
                allocator,
                "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>",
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
        .hy41 => {
            // Matches `tencent/Hy4.1-flash-INT4` `chat_template.jinja` (`render_tools_prompt`).
            try out.appendSlice(
                allocator,
                "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
            );
            for (tools.array.items, 0..) |t, i| {
                if (i != 0) try out.append(allocator, '\n');
                const def = try extractToolDef(t);
                try appendToolDefJson(allocator, out, def, false, false, false);
            }
            try out.appendSlice(
                allocator,
                "\n</tools>\n\nFor function call returns, you should first print " ++ hy_toolcalls_open ++
                    "\nFor each function call, you should return object like:\n" ++
                    hy_toolcall_open ++ "{function-name}" ++
                    hy_argkey_open ++ "{arg-key-1}" ++ hy_argkey_close ++
                    hy_argvalue_open ++ "{arg-value-1}" ++ hy_argvalue_close ++
                    hy_argkey_open ++ "{arg-key-2}" ++ hy_argkey_close ++
                    hy_argvalue_open ++ "{arg-value-2}" ++ hy_argvalue_close ++
                    "..." ++ hy_toolcall_close ++
                    "\nAt the end of function call returns, you should print " ++ hy_toolcalls_close,
            );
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

/// Appends Muse Glimmer `# Valid recipients: ...` footer matching `chat_template.jinja` (`render_valid_recipients`).
pub fn appendMuseValidRecipients(allocator: std.mem.Allocator, out: *std.ArrayList(u8), tools: ?std.json.Value) !void {
    const has_tools = if (tools) |tv| (tv == .array and tv.array.items.len > 0) else false;
    try out.appendSlice(
        allocator,
        "Use the appropriate recipient for each message:\n\n" ++
            "- \"self\": private reasoning and tool planning.\n" ++
            "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n",
    );
    if (has_tools) {
        try out.appendSlice(allocator, "- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    try out.appendSlice(
        allocator,
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n" ++
            "# Valid recipients: \"self\", \"commentary\"",
    );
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
            .chatml, .qwen4, .lfm3 => {
                if (i != 0) try out.appendSlice(allocator, if (tpl == .lfm3) "\n\n" else if (tpl == .qwen4) "" else "\n");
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
            .hy41 => {
                if (i == 0) try out.appendSlice(allocator, hy_toolcalls_open);
                try out.appendSlice(allocator, hy_toolcall_open);
                try out.appendSlice(allocator, nc.name);
                if (nc.args_val) |av| {
                    if (av == .object) {
                        var it = av.object.iterator();
                        while (it.next()) |entry| {
                            try out.appendSlice(allocator, hy_argkey_open);
                            try out.appendSlice(allocator, entry.key_ptr.*);
                            try out.appendSlice(allocator, hy_argkey_close);
                            try out.appendSlice(allocator, hy_argvalue_open);
                            try appendParamValueText(allocator, out, entry.value_ptr.*);
                            try out.appendSlice(allocator, hy_argvalue_close);
                        }
                    }
                }
                try out.appendSlice(allocator, hy_toolcall_close);
                if (i + 1 == tool_calls.array.items.len) try out.appendSlice(allocator, hy_toolcalls_close);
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
        .qwen4 => try out.appendSlice(allocator, "<|im_start|>tool\n"),
        .lfm3 => try out.appendSlice(allocator, "<|im_start|>tool\n<tool_response>\n"),
        .deepseek41 => try out.appendSlice(allocator, "<｜tool▁output▁begin｜>"),
        .muse_glimmer => {
            try out.appendSlice(allocator, "<|start|>tool ");
            try out.appendSlice(allocator, tool_name);
            try out.appendSlice(allocator, "<|message|><tool_output name=\"");
            try out.appendSlice(allocator, tool_name);
            try out.appendSlice(allocator, "\">\n");
        },
        .hy41 => try out.appendSlice(allocator, hy_start ++ "tool" ++ hy_middle ++ hy_toolresponse_open),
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
        .qwen4 => try out.appendSlice(allocator, "\n<|im_end|>\n"),
        .lfm3 => try out.appendSlice(allocator, "\n</tool_response><|im_end|>\n"),
        .deepseek41 => try out.appendSlice(allocator, "<｜tool▁output▁end｜>"),
        .muse_glimmer => try out.appendSlice(allocator, "\n</tool_output><|eot|>"),
        .hy41 => try out.appendSlice(allocator, hy_toolresponse_close ++ hy_end),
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

/// Extract a tool-call arguments JSON object/array from a parsed envelope object.
/// Supports `"object"`/`"array"` values (preserving raw token formatting when
/// possible) and stringified JSON objects/arrays (recovered conservatively).
fn dupEnvelopeArgsJson(
    allocator: std.mem.Allocator,
    raw_envelope: []const u8,
    obj: std.json.ObjectMap,
    primary_key: []const u8,
    fallback_key: ?[]const u8,
) !?[]u8 {
    const key = if (obj.contains(primary_key))
        primary_key
    else if (fallback_key) |fk|
        (if (obj.contains(fk)) fk else return try allocator.dupe(u8, "{}"))
    else
        return try allocator.dupe(u8, "{}");

    const args_v = obj.get(key).?;
    return switch (args_v) {
        .object, .array => blk: {
            if (extractJsonMemberRaw(raw_envelope, key)) |raw_args| {
                break :blk try allocator.dupe(u8, raw_args);
            }
            var buf = std.ArrayList(u8).empty;
            errdefer buf.deinit(allocator);
            try recovery.appendJsonValueMode(allocator, &buf, args_v, .plain);
            break :blk try buf.toOwnedSlice(allocator);
        },
        .string => |s| blk: {
            if (s.len == 0) break :blk try allocator.dupe(u8, "{}");
            break :blk try recovery.recoverArgs(allocator, s, &.{});
        },
        else => null,
    };
}

/// JSON-Schema parameter types inferred from OpenAI tool declarations (matching `qwen4_detector.py`).
pub const ParamSchemaType = enum {
    unknown,
    string,
    integer,
    number,
    boolean,
    object,
    array,
    null_type,
};

pub const ParamSchema = struct {
    name: []u8,
    kind: ParamSchemaType,
};

pub const ToolSchema = struct {
    name: []u8,
    params: []ParamSchema,
};

pub fn freeToolSchemas(allocator: std.mem.Allocator, schemas: []ToolSchema) void {
    for (schemas) |ts| {
        allocator.free(ts.name);
        for (ts.params) |ps| allocator.free(ps.name);
        if (ts.params.len > 0) allocator.free(ts.params);
    }
    if (schemas.len > 0) allocator.free(schemas);
}

fn parseSchemaTypeName(s: []const u8) ParamSchemaType {
    if (std.ascii.eqlIgnoreCase(s, "string")) return .string;
    if (std.ascii.eqlIgnoreCase(s, "integer")) return .integer;
    if (std.ascii.eqlIgnoreCase(s, "number") or std.ascii.eqlIgnoreCase(s, "float")) return .number;
    if (std.ascii.eqlIgnoreCase(s, "boolean") or std.ascii.eqlIgnoreCase(s, "bool")) return .boolean;
    if (std.ascii.eqlIgnoreCase(s, "object") or std.ascii.eqlIgnoreCase(s, "dict")) return .object;
    if (std.ascii.eqlIgnoreCase(s, "array") or std.ascii.eqlIgnoreCase(s, "list")) return .array;
    if (std.ascii.eqlIgnoreCase(s, "null")) return .null_type;
    return .unknown;
}

/// Mirrors `qwen4_detector.py::_schema_type`.
pub fn inferSchemaType(schema: std.json.Value) ParamSchemaType {
    const obj = switch (schema) {
        .object => |o| o,
        else => return .unknown,
    };
    if (obj.get("type")) |tv| {
        switch (tv) {
            .string => |s| {
                const st = parseSchemaTypeName(s);
                if (st != .unknown) return st;
            },
            .array => |arr| {
                for (arr.items) |item| {
                    if (item == .string and !std.ascii.eqlIgnoreCase(item.string, "null")) {
                        const st = parseSchemaTypeName(item.string);
                        if (st != .unknown) return st;
                    }
                }
                if (arr.items.len > 0) return .null_type;
            },
            else => {},
        }
    }
    for ([_][]const u8{ "anyOf", "oneOf" }) |uk| {
        if (obj.get(uk)) |uv| {
            if (uv == .array) {
                for (uv.array.items) |choice| {
                    const st = inferSchemaType(choice);
                    if (st != .unknown and st != .null_type) return st;
                }
            }
        }
    }
    if (obj.get("properties") != null) return .object;
    if (obj.get("items") != null) return .array;
    if (obj.get("enum")) |ev| {
        if (ev == .array) {
            var seen_non_null = false;
            var all_str = true;
            var all_bool = true;
            var all_int = true;
            var all_num = true;
            for (ev.array.items) |item| {
                if (item == .null) continue;
                seen_non_null = true;
                switch (item) {
                    .string => {
                        all_bool = false;
                        all_int = false;
                        all_num = false;
                    },
                    .bool => {
                        all_str = false;
                        all_int = false;
                        all_num = false;
                    },
                    .integer => {
                        all_str = false;
                        all_bool = false;
                    },
                    .float => {
                        all_str = false;
                        all_bool = false;
                        all_int = false;
                    },
                    .number_string => |ns| {
                        all_str = false;
                        all_bool = false;
                        if (std.fmt.parseInt(i64, ns, 10) == error.InvalidCharacter) all_int = false;
                    },
                    else => {
                        all_str = false;
                        all_bool = false;
                        all_int = false;
                        all_num = false;
                    },
                }
            }
            if (!seen_non_null) return .null_type;
            if (all_str) return .string;
            if (all_bool) return .boolean;
            if (all_int) return .integer;
            if (all_num) return .number;
        }
    }
    return .unknown;
}

/// Extracts parameter JSON-Schema types from an OpenAI/Anthropic `tools` array.
pub fn extractToolSchemas(allocator: std.mem.Allocator, tools: std.json.Value) ![]ToolSchema {
    if (tools != .array or tools.array.items.len == 0) return &.{};
    var out = std.ArrayList(ToolSchema).empty;
    errdefer freeToolSchemas(allocator, out.items);
    for (tools.array.items) |t| {
        const def = extractToolDef(t) catch continue;
        var params = std.ArrayList(ParamSchema).empty;
        errdefer {
            for (params.items) |ps| allocator.free(ps.name);
            params.deinit(allocator);
        }
        if (def.parameters) |pv| {
            if (pv == .object) {
                if (pv.object.get("properties")) |props_v| {
                    if (props_v == .object) {
                        var it = props_v.object.iterator();
                        while (it.next()) |e| {
                            const kind = inferSchemaType(e.value_ptr.*);
                            const pname = try allocator.dupe(u8, e.key_ptr.*);
                            errdefer allocator.free(pname);
                            try params.append(allocator, .{ .name = pname, .kind = kind });
                        }
                    }
                }
            }
        }
        const fname = try allocator.dupe(u8, def.name);
        errdefer allocator.free(fname);
        try out.append(allocator, .{ .name = fname, .params = try params.toOwnedSlice(allocator) });
    }
    return try out.toOwnedSlice(allocator);
}

pub fn lookupParamSchemaType(schemas: []const ToolSchema, fn_name: []const u8, param_name: []const u8) ParamSchemaType {
    for (schemas) |ts| {
        if (!std.mem.eql(u8, ts.name, fn_name)) continue;
        for (ts.params) |ps| {
            if (std.mem.eql(u8, ps.name, param_name)) return ps.kind;
        }
        return .unknown;
    }
    return .unknown;
}

/// Normalizes common Python-style literals (`True`/`False`/`None`, single-quoted
/// containers like `['Friends']` or `{'a': True}`) to valid JSON when strict JSON fails.
/// Returns owned slice on change, or null if input is unchanged/unrecognized.
fn normalizePythonLiteral(allocator: std.mem.Allocator, trimmed: []const u8) !?[]u8 {
    if (std.mem.eql(u8, trimmed, "True")) return try allocator.dupe(u8, "true");
    if (std.mem.eql(u8, trimmed, "False")) return try allocator.dupe(u8, "false");
    if (std.mem.eql(u8, trimmed, "None")) return try allocator.dupe(u8, "null");
    if (trimmed.len < 2 or (trimmed[0] != '[' and trimmed[0] != '{')) return null;

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var changed = false;
    var i: usize = 0;
    var in_double = false;
    var in_single = false;
    while (i < trimmed.len) {
        const c = trimmed[i];
        if (in_double) {
            try out.append(allocator, c);
            if (c == '\\' and i + 1 < trimmed.len) {
                i += 1;
                try out.append(allocator, trimmed[i]);
            } else if (c == '"') {
                in_double = false;
            }
            i += 1;
            continue;
        }
        if (in_single) {
            if (c == '\\' and i + 1 < trimmed.len) {
                const nxt = trimmed[i + 1];
                if (nxt == '\'') {
                    try out.append(allocator, '\'');
                } else {
                    try out.append(allocator, '\\');
                    try out.append(allocator, nxt);
                }
                i += 2;
                changed = true;
                continue;
            }
            if (c == '\'') {
                try out.append(allocator, '"');
                in_single = false;
                changed = true;
            } else if (c == '"') {
                try out.appendSlice(allocator, "\\\"");
                changed = true;
            } else {
                try out.append(allocator, c);
            }
            i += 1;
            continue;
        }
        if (c == '"') {
            in_double = true;
            try out.append(allocator, c);
            i += 1;
            continue;
        }
        if (c == '\'') {
            in_single = true;
            try out.append(allocator, '"');
            changed = true;
            i += 1;
            continue;
        }
        const is_ident_start = (c == 'T' or c == 'F' or c == 'N') and
            (i == 0 or (!std.ascii.isAlphanumeric(trimmed[i - 1]) and trimmed[i - 1] != '_'));
        if (is_ident_start) {
            const repls = [_]struct { py: []const u8, js: []const u8 }{
                .{ .py = "True", .js = "true" },
                .{ .py = "False", .js = "false" },
                .{ .py = "None", .js = "null" },
            };
            var matched = false;
            for (repls) |r| {
                if (std.mem.startsWith(u8, trimmed[i..], r.py)) {
                    const end = i + r.py.len;
                    const boundary = (end == trimmed.len) or (!std.ascii.isAlphanumeric(trimmed[end]) and trimmed[end] != '_');
                    if (boundary) {
                        try out.appendSlice(allocator, r.js);
                        i = end;
                        changed = true;
                        matched = true;
                        break;
                    }
                }
            }
            if (matched) continue;
        }
        try out.append(allocator, c);
        i += 1;
    }
    if (!changed or in_single or in_double) {
        out.deinit(allocator);
        return null;
    }
    return try out.toOwnedSlice(allocator);
}

/// Parses a JSON number token as an exact `i64` without lossy `f64` conversion or
/// `@intFromFloat` traps: accepts plain `i64` integers (`5`), trailing-zero decimals
/// (`9007199254740993.0`, `-12.00`), and exact in-range integral exponents (`1e3` -> `1000`,
/// `1.25e2` -> `125`, `100e-2` -> `1`). Rejects fractional values (`1.5e0`, `12e-1`) and
/// values outside `i64` (`1e100`, `9223372036854775808`).
fn parseExactJsonInt(ns: []const u8) ?i64 {
    if (ns.len == 0) return null;
    if (std.fmt.parseInt(i64, ns, 10)) |v| return v else |_| {}

    var i: usize = 0;
    var neg = false;
    if (ns[i] == '-') {
        neg = true;
        i += 1;
        if (i >= ns.len) return null;
    }

    const exp_idx = std.mem.indexOfAnyPos(u8, ns, i, "eE");
    const mant = if (exp_idx) |ei| ns[i..ei] else ns[i..];
    var exp: i64 = 0;
    if (exp_idx) |ei| {
        const exp_str = ns[ei + 1 ..];
        if (exp_str.len == 0) return null;
        var e_start: usize = 0;
        var e_neg = false;
        if (exp_str[0] == '+' or exp_str[0] == '-') {
            e_neg = exp_str[0] == '-';
            e_start = 1;
            if (e_start >= exp_str.len) return null;
        }
        const e_cap: i64 = @as(i64, @intCast(ns.len)) + 32;
        var e_mag: i64 = 0;
        for (exp_str[e_start..]) |ch| {
            if (ch < '0' or ch > '9') return null;
            if (e_mag < e_cap) {
                e_mag = e_mag * 10 + @as(i64, ch - '0');
            }
        }
        exp = if (e_neg) -e_mag else e_mag;
    }

    const dot_rel = std.mem.indexOfScalar(u8, mant, '.');
    const int_part = if (dot_rel) |d| mant[0..d] else mant;
    const frac_part = if (dot_rel) |d| mant[d + 1 ..] else "";
    if (int_part.len == 0 or (dot_rel != null and frac_part.len == 0)) return null;

    var sig_buf: [32]u8 = undefined;
    var saw_nonzero = false;
    var total_digits: i64 = 0;
    var trailing_zeros: i64 = 0;

    for (int_part) |ch| {
        if (ch < '0' or ch > '9') return null;
        if (ch == '0' and !saw_nonzero) continue;
        saw_nonzero = true;
        if (ch == '0') trailing_zeros += 1 else trailing_zeros = 0;
        if (total_digits < sig_buf.len) sig_buf[@intCast(total_digits)] = ch;
        total_digits += 1;
    }
    for (frac_part) |ch| {
        if (ch < '0' or ch > '9') return null;
        if (ch == '0' and !saw_nonzero) {
            exp -= 1;
            continue;
        }
        saw_nonzero = true;
        if (ch == '0') trailing_zeros += 1 else trailing_zeros = 0;
        if (total_digits < sig_buf.len) sig_buf[@intCast(total_digits)] = ch;
        total_digits += 1;
        exp -= 1;
    }
    if (!saw_nonzero) return 0;

    const trimmed_len_i64 = total_digits - trailing_zeros;
    const eff_exp = exp + trailing_zeros;
    if (eff_exp < 0) return null;
    if (trimmed_len_i64 > 19 or trimmed_len_i64 + eff_exp > 19) return null;
    const trimmed_len: usize = @intCast(trimmed_len_i64);

    var mag: u64 = 0;
    for (sig_buf[0..trimmed_len]) |ch| {
        mag = std.math.mul(u64, mag, 10) catch return null;
        mag = std.math.add(u64, mag, @as(u64, ch - '0')) catch return null;
    }
    var z: i64 = 0;
    while (z < eff_exp) : (z += 1) {
        mag = std.math.mul(u64, mag, 10) catch return null;
    }

    if (neg) {
        const min_abs: u64 = @as(u64, std.math.maxInt(i64)) + 1;
        if (mag > min_abs) return null;
        if (mag == min_abs) return std.math.minInt(i64);
        return -@as(i64, @intCast(mag));
    }
    if (mag > @as(u64, std.math.maxInt(i64))) return null;
    return @intCast(mag);
}

fn jsonValueMatchesSchema(val: std.json.Value, schema_type: ParamSchemaType) bool {
    return switch (schema_type) {
        .unknown => true,
        .string => val == .string,
        .integer => switch (val) {
            .integer => true,
            .float => |f| std.math.isFinite(f) and @trunc(f) == f and
                f >= @as(f64, @floatFromInt(std.math.minInt(i64))) and
                f < 9223372036854775808.0,
            .number_string => |ns| parseExactJsonInt(ns) != null,
            else => false,
        },
        .number => val == .integer or val == .float or val == .number_string,
        .boolean => val == .bool,
        .object => val == .object,
        .array => val == .array,
        .null_type => val == .null,
    };
}

/// Parse Qwen3/Qwen4 & LFM3 XML tool calls:
/// `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>\n</tool_call>`
/// with conservative JSON-inside-`<tool_call>{"name":...,"arguments":...}</tool_call>` fallback.
/// Scans all `<tool_call>...</tool_call>` blocks even when prose appears between/after them
/// (matching `qwen4_detector.py::_CALL_RE.finditer`).
fn parseQwenXmlFallible(allocator: std.mem.Allocator, req_id: u64, raw: []const u8) !ParsedOutput {
    return parseQwenXmlFallibleWithSchemas(allocator, req_id, raw, &.{}, false);
}

fn parseQwenXmlFallibleWithSchemas(
    allocator: std.mem.Allocator,
    req_id: u64,
    raw: []const u8,
    schemas: []const ToolSchema,
    allow_python_literals: bool,
) !ParsedOutput {
    const first = std.mem.indexOf(u8, raw, qwen_tool_open) orelse return emptyParsedOutput(allocator, raw);
    var content_buf = std.ArrayList(u8).empty;
    errdefer content_buf.deinit(allocator);
    try content_buf.appendSlice(allocator, raw[0..first]);

    var calls = std.ArrayList(ToolCall).empty;
    errdefer freeCalls(allocator, &calls);

    const qwen_markers = [_][]const u8{qwen_tool_close};
    var scan: usize = first;
    while (std.mem.indexOfPos(u8, raw, scan, qwen_tool_open)) |open_idx| {
        var cursor = open_idx + qwen_tool_open.len;
        while (cursor < raw.len and isWs(raw[cursor])) cursor += 1;
        if (cursor >= raw.len) break;

        var owned_name: ?[]u8 = null;
        var owned_args: ?[]u8 = null;
        errdefer {
            if (owned_name) |n| allocator.free(n);
            if (owned_args) |a| allocator.free(a);
        }

        if (std.mem.startsWith(u8, raw[cursor..], qwen_func_prefix)) {
            cursor += qwen_func_prefix.len;
            const name_end = std.mem.indexOfScalarPos(u8, raw, cursor, '>') orelse {
                scan = open_idx + qwen_tool_open.len;
                continue;
            };
            const fn_name = std.mem.trim(u8, raw[cursor..name_end], " \t\r\n");
            if (!isValidToolName(fn_name)) {
                scan = name_end + 1;
                continue;
            }
            cursor = name_end + 1;

            var args_json = std.ArrayList(u8).empty;
            defer args_json.deinit(allocator);
            try args_json.append(allocator, '{');
            var first_param = true;
            var saw_func_close = false;
            var param_err = false;

            while (cursor < raw.len) {
                while (cursor < raw.len and isWs(raw[cursor])) cursor += 1;
                if (std.mem.startsWith(u8, raw[cursor..], qwen_func_close)) {
                    cursor += qwen_func_close.len;
                    saw_func_close = true;
                    break;
                }
                if (!std.mem.startsWith(u8, raw[cursor..], qwen_param_prefix)) {
                    param_err = true;
                    break;
                }
                cursor += qwen_param_prefix.len;
                const p_end = std.mem.indexOfScalarPos(u8, raw, cursor, '>') orelse {
                    param_err = true;
                    break;
                };
                const p_name = std.mem.trim(u8, raw[cursor..p_end], " \t\r\n");
                if (p_name.len == 0) {
                    param_err = true;
                    break;
                }
                cursor = p_end + 1;

                const close_idx = std.mem.indexOfPos(u8, raw, cursor, qwen_param_close);
                const next_p_idx = std.mem.indexOfPos(u8, raw, cursor, qwen_param_prefix);
                const val_end = if (close_idx) |ci|
                    (if (next_p_idx) |ni| @min(ci, ni) else ci)
                else {
                    param_err = true;
                    break;
                };
                const val = trimWrappingNewlines(raw[cursor..val_end]);
                cursor = if (close_idx != null and val_end == close_idx.?) val_end + qwen_param_close.len else val_end;

                if (!first_param) try args_json.append(allocator, ',');
                first_param = false;
                try appendJsonString(allocator, &args_json, p_name, false);
                try args_json.append(allocator, ':');
                const p_schema = lookupParamSchemaType(schemas, fn_name, p_name);
                try appendTypedJsonParamWithOpts(allocator, &args_json, val, false, p_schema, allow_python_literals);
            }
            if (!saw_func_close or param_err) {
                scan = open_idx + qwen_tool_open.len;
                continue;
            }
            try args_json.append(allocator, '}');
            owned_name = try allocator.dupe(u8, fn_name);
            owned_args = try args_json.toOwnedSlice(allocator);
        } else if (raw[cursor] == '{') {
            const rel_end = recovery.findToolJsonEnd(raw[cursor..], &qwen_markers) orelse {
                scan = open_idx + qwen_tool_open.len;
                continue;
            };
            const raw_obj = raw[cursor .. cursor + rel_end];
            cursor += rel_end;
            const repaired = (try recovery.recoverArgs(allocator, raw_obj, &qwen_markers)) orelse {
                scan = cursor;
                continue;
            };
            defer allocator.free(repaired);
            var arena = std.heap.ArenaAllocator.init(allocator);
            defer arena.deinit();
            const parsed = std.json.parseFromSlice(std.json.Value, arena.allocator(), repaired, .{ .parse_numbers = false }) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => {
                    scan = cursor;
                    continue;
                },
            };
            if (parsed.value != .object) {
                scan = cursor;
                continue;
            }
            const name_v = parsed.value.object.get("name") orelse {
                scan = cursor;
                continue;
            };
            if (name_v != .string or !isValidToolName(name_v.string)) {
                scan = cursor;
                continue;
            }
            owned_args = (try dupEnvelopeArgsJson(allocator, repaired, parsed.value.object, "arguments", "parameters")) orelse {
                scan = cursor;
                continue;
            };
            owned_name = try allocator.dupe(u8, name_v.string);
        } else {
            scan = open_idx + qwen_tool_open.len;
            continue;
        }

        while (cursor < raw.len and isWs(raw[cursor])) cursor += 1;
        if (!std.mem.startsWith(u8, raw[cursor..], qwen_tool_close)) {
            if (owned_name) |n| allocator.free(n);
            owned_name = null;
            if (owned_args) |a| allocator.free(a);
            owned_args = null;
            scan = open_idx + qwen_tool_open.len;
            continue;
        }
        cursor += qwen_tool_close.len;
        scan = cursor;

        const id = try makeToolCallId(allocator, req_id, calls.items.len);
        errdefer allocator.free(id);
        try calls.append(allocator, .{ .id = id, .name = owned_name.?, .arguments = owned_args.? });
        owned_name = null;
        owned_args = null;
    }

    if (calls.items.len == 0) return error.InvalidToolCall;
    return .{
        .content = try content_buf.toOwnedSlice(allocator),
        .calls = try calls.toOwnedSlice(allocator),
    };
}

/// Append a DSML / ATEM / Qwen XML parameter value as JSON:
/// if `force_string` is true, always quote as string; otherwise try strict JSON
/// parse, then conservative recovery for structured `{...}`/`[...]` values, and
/// fall back to quoting as a string. Plain scalar strings are never altered.
fn appendTypedJsonParam(allocator: std.mem.Allocator, out: *std.ArrayList(u8), val: []const u8, force_string: bool) !void {
    return appendTypedJsonParamWithOpts(allocator, out, val, force_string, .unknown, false);
}

fn appendTypedJsonParamWithOpts(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    val: []const u8,
    force_string: bool,
    schema_type: ParamSchemaType,
    allow_python_literals: bool,
) !void {
    // When schema declares "string", always preserve exact raw text (never coerce "02138" -> 2138).
    if (force_string or schema_type == .string) {
        try appendJsonString(allocator, out, val, false);
        return;
    }
    const trimmed = std.mem.trim(u8, val, " \t\r\n");
    if (trimmed.len > 0) {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        if (std.json.parseFromSlice(std.json.Value, arena.allocator(), trimmed, .{ .parse_numbers = false })) |parsed| {
            if (jsonValueMatchesSchema(parsed.value, schema_type)) {
                if (schema_type == .integer) {
                    if (parsed.value == .number_string) {
                        if (parseExactJsonInt(parsed.value.number_string)) |exact| {
                            var ibuf: [32]u8 = undefined;
                            try out.appendSlice(allocator, try std.fmt.bufPrint(&ibuf, "{d}", .{exact}));
                            return;
                        }
                    }
                }
                try out.appendSlice(allocator, trimmed);
                return;
            }
            // If schema expects a non-string JSON type and the value was JSON-string-wrapped (e.g. "5" or "[3, 5]"), unwrap once.
            if (parsed.value == .string and schema_type != .unknown and schema_type != .string) {
                const inner = std.mem.trim(u8, parsed.value.string, " \t\r\n");
                if (inner.len > 0) {
                    if (std.json.parseFromSlice(std.json.Value, arena.allocator(), inner, .{ .parse_numbers = false })) |ip| {
                        if (jsonValueMatchesSchema(ip.value, schema_type)) {
                            if (schema_type == .integer and ip.value == .number_string) {
                                if (parseExactJsonInt(ip.value.number_string)) |exact| {
                                    var ibuf: [32]u8 = undefined;
                                    try out.appendSlice(allocator, try std.fmt.bufPrint(&ibuf, "{d}", .{exact}));
                                    return;
                                }
                            }
                            try out.appendSlice(allocator, inner);
                            return;
                        }
                    } else |_| {}
                    if (allow_python_literals) {
                        if (try normalizePythonLiteral(allocator, inner)) |norm| {
                            defer allocator.free(norm);
                            if (std.json.parseFromSlice(std.json.Value, arena.allocator(), norm, .{ .parse_numbers = false })) |ip2| {
                                if (jsonValueMatchesSchema(ip2.value, schema_type)) {
                                    try out.appendSlice(allocator, norm);
                                    return;
                                }
                            } else |_| {}
                        }
                    }
                }
            }
            // Parsed as strict JSON of an incompatible type -> preserve raw text as string.
            try appendJsonString(allocator, out, val, false);
            return;
        } else |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {},
        }
        // Try Python-style literal normalization (`True`/`False`/`None`, `['Friends']`, `{'k': True}`)
        // only on the schema-aware Qwen4 path so DSML/ATEM free-form strings stay verbatim.
        if (allow_python_literals) {
            if (try normalizePythonLiteral(allocator, trimmed)) |norm| {
                defer allocator.free(norm);
                if (std.json.parseFromSlice(std.json.Value, arena.allocator(), norm, .{ .parse_numbers = false })) |parsed_py| {
                    if (jsonValueMatchesSchema(parsed_py.value, schema_type)) {
                        try out.appendSlice(allocator, norm);
                        return;
                    }
                } else |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => {},
                }
            }
        }
        if (trimmed[0] == '{' or trimmed[0] == '[') {
            if (try recovery.recoverArgs(allocator, trimmed, &.{})) |repaired| {
                defer allocator.free(repaired);
                if (std.json.parseFromSlice(std.json.Value, arena.allocator(), repaired, .{ .parse_numbers = false })) |pr| {
                    if (jsonValueMatchesSchema(pr.value, schema_type)) {
                        try out.appendSlice(allocator, repaired);
                        return;
                    }
                } else |_| {}
            }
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

const inkling_end_markers = [_][]const u8{ inkling_end_message, inkling_end_sampling };

fn parseInklingToolJson(
    allocator: std.mem.Allocator,
    req_id: u64,
    index: usize,
    payload: []const u8,
) !?ToolCall {
    const trimmed = std.mem.trim(u8, payload, " \t\r\n");
    if (trimmed.len == 0 or trimmed[0] != '{') return null;
    const end_pos = recovery.findToolJsonEnd(trimmed, &inkling_end_markers) orelse
        return null;
    const json_slice = trimmed[0..end_pos];
    const repaired = (try recovery.recoverArgs(allocator, json_slice, &inkling_end_markers)) orelse return null;
    defer allocator.free(repaired);
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const parsed = std.json.parseFromSlice(std.json.Value, arena.allocator(), repaired, .{ .parse_numbers = false }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    if (parsed.value != .object) return null;
    const name_v = parsed.value.object.get("name") orelse return null;
    if (name_v != .string or !isValidToolName(name_v.string)) return null;
    const owned_args = (try dupEnvelopeArgsJson(allocator, repaired, parsed.value.object, "args", "arguments")) orelse return null;
    errdefer allocator.free(owned_args);
    const id = try makeToolCallId(allocator, req_id, index);
    errdefer allocator.free(id);
    const owned_name = try allocator.dupe(u8, name_v.string);
    errdefer allocator.free(owned_name);
    return .{ .id = id, .name = owned_name, .arguments = owned_args };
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
            const rel_end = recovery.jsonValueEnd(raw[i..]) orelse return null;
            return i + rel_end;
        },
        else => {
            while (i < raw.len and !isWs(raw[i]) and raw[i] != ',' and raw[i] != '}' and raw[i] != ']') i += 1;
            return if (i > start) i else null;
        },
    }
}

/// Parse Hy4.1-Flash native tool calls:
/// `<tool_calls:opensource><tool_call:opensource>NAME<arg_key:opensource>K</arg_key:opensource><arg_value:opensource>V</arg_value:opensource></tool_call:opensource></tool_calls:opensource>`.
fn parseHy41Fallible(allocator: std.mem.Allocator, req_id: u64, raw: []const u8) !ParsedOutput {
    const calls_open = std.mem.indexOf(u8, raw, hy_toolcalls_open);
    const first_call = std.mem.indexOf(u8, raw, hy_toolcall_open);
    const first_pos = if (calls_open) |co|
        (if (first_call) |fc| @min(co, fc) else co)
    else
        (first_call orelse return emptyParsedOutput(allocator, raw));

    const content = try allocator.dupe(u8, raw[0..first_pos]);
    errdefer allocator.free(content);
    var calls = std.ArrayList(ToolCall).empty;
    errdefer freeCalls(allocator, &calls);

    var cursor = first_pos;
    if (calls_open) |co| {
        if (co == first_pos) cursor += hy_toolcalls_open.len;
    }

    while (cursor < raw.len) {
        while (cursor < raw.len and isWs(raw[cursor])) cursor += 1;
        if (cursor >= raw.len) break;
        if (std.mem.startsWith(u8, raw[cursor..], hy_toolcalls_close)) {
            cursor += hy_toolcalls_close.len;
            break;
        }
        if (!std.mem.startsWith(u8, raw[cursor..], hy_toolcall_open)) return error.InvalidToolCall;
        cursor += hy_toolcall_open.len;
        const call_end = std.mem.indexOfPos(u8, raw, cursor, hy_toolcall_close) orelse return error.InvalidToolCall;
        const body = raw[cursor..call_end];
        cursor = call_end + hy_toolcall_close.len;

        const first_key = std.mem.indexOf(u8, body, hy_argkey_open);
        const fn_name = std.mem.trim(u8, if (first_key) |fk| body[0..fk] else body, " \t\r\n");
        if (!isValidToolName(fn_name)) return error.InvalidToolCall;

        var args_json = std.ArrayList(u8).empty;
        errdefer args_json.deinit(allocator);
        try args_json.append(allocator, '{');
        var first_param = true;
        var p_cursor: usize = first_key orelse body.len;
        while (p_cursor < body.len) {
            const k_start = std.mem.indexOfPos(u8, body, p_cursor, hy_argkey_open) orelse break;
            const k_after = k_start + hy_argkey_open.len;
            const k_end = std.mem.indexOfPos(u8, body, k_after, hy_argkey_close) orelse return error.InvalidToolCall;
            const k_name = std.mem.trim(u8, body[k_after..k_end], " \t\r\n");
            if (k_name.len == 0) return error.InvalidToolCall;
            const v_start = std.mem.indexOfPos(u8, body, k_end + hy_argkey_close.len, hy_argvalue_open) orelse return error.InvalidToolCall;
            const v_after = v_start + hy_argvalue_open.len;
            const v_end = std.mem.indexOfPos(u8, body, v_after, hy_argvalue_close) orelse return error.InvalidToolCall;
            const v_raw = body[v_after..v_end];

            if (!first_param) try args_json.append(allocator, ',');
            first_param = false;
            try appendJsonString(allocator, &args_json, k_name, false);
            try args_json.append(allocator, ':');
            try appendTypedJsonParam(allocator, &args_json, v_raw, false);
            p_cursor = v_end + hy_argvalue_close.len;
        }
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

pub fn parseOutputForTemplate(allocator: std.mem.Allocator, tpl: ChatTemplate, req_id: u64, raw: []const u8) !ParsedOutput {
    return parseOutputForTemplateWithSchemas(allocator, tpl, req_id, raw, &.{});
}

pub fn parseOutputForTemplateWithSchemas(
    allocator: std.mem.Allocator,
    tpl: ChatTemplate,
    req_id: u64,
    raw: []const u8,
    schemas: []const ToolSchema,
) !ParsedOutput {
    return switch (Protocol.fromTemplate(tpl)) {
        .mistral5 => mistral5_tools.parseOutput(allocator, req_id, raw),
        .qwen_xml => parseQwenXmlFallibleWithSchemas(allocator, req_id, raw, schemas, tpl == .qwen4) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => emptyParsedOutput(allocator, raw),
        },
        .dsml => parseDsmlFallible(allocator, req_id, raw) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => emptyParsedOutput(allocator, raw),
        },
        .hy41 => parseHy41Fallible(allocator, req_id, raw) catch |err| switch (err) {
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
            const call = (try parseInklingToolJson(allocator, req_id, 0, raw[first + inkling_content_invoke_json.len ..])) orelse {
                allocator.free(content);
                calls.deinit(allocator);
                break :blk try emptyParsedOutput(allocator, raw);
            };
            try calls.append(allocator, call);
            break :blk .{ .content = content, .calls = try calls.toOwnedSlice(allocator) };
        },
    };
}

// ---------------------------------------------------------------------------
// Streaming multi-family parser (reasoning + content + buffered tool calls)
// ---------------------------------------------------------------------------

pub const ToolCallDelta = struct {
    index: usize,
    /// Non-empty on the first chunk for a tool call (signals stream open / block start).
    id: []u8 = &.{},
    name: []u8 = &.{},
    /// Incremental JSON fragment for `function.arguments` (OpenAI) / `partial_json` (Anthropic).
    arguments_delta: []u8 = &.{},

    pub fn deinit(self: *ToolCallDelta, allocator: std.mem.Allocator) void {
        if (self.id.len > 0) allocator.free(self.id);
        if (self.name.len > 0) allocator.free(self.name);
        if (self.arguments_delta.len > 0) allocator.free(self.arguments_delta);
        self.* = .{ .index = 0 };
    }
};

pub const StreamSegments = struct {
    segments: []reasoning.Segment = &.{},
    tool_deltas: []ToolCallDelta = &.{},

    pub fn deinit(self: *StreamSegments, allocator: std.mem.Allocator) void {
        for (self.segments) |seg| allocator.free(seg.text);
        if (self.segments.len > 0) allocator.free(self.segments);
        for (self.tool_deltas) |*td| td.deinit(allocator);
        if (self.tool_deltas.len > 0) allocator.free(self.tool_deltas);
        self.segments = &.{};
        self.tool_deltas = &.{};
    }
};

fn appendJsonEscapedContent(allocator: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            0x08 => try out.appendSlice(allocator, "\\b"),
            0x0c => try out.appendSlice(allocator, "\\f"),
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
}

fn pushToolDelta(
    allocator: std.mem.Allocator,
    list: *std.ArrayList(ToolCallDelta),
    index: usize,
    id: ?[]const u8,
    name: ?[]const u8,
    args_delta: []const u8,
) !void {
    if (id == null and name == null and args_delta.len == 0) return;
    const owned_id: []u8 = if (id) |v| try allocator.dupe(u8, v) else &.{};
    errdefer if (owned_id.len > 0) allocator.free(owned_id);
    const owned_name: []u8 = if (name) |v| try allocator.dupe(u8, v) else &.{};
    errdefer if (owned_name.len > 0) allocator.free(owned_name);
    const owned_args: []u8 = if (args_delta.len > 0) try allocator.dupe(u8, args_delta) else &.{};
    errdefer if (owned_args.len > 0) allocator.free(owned_args);
    try list.append(allocator, .{
        .index = index,
        .id = owned_id,
        .name = owned_name,
        .arguments_delta = owned_args,
    });
}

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

const IncToolPhase = enum {
    seek_tool,
    seek_func,
    in_func,
    in_param_val,
    seek_tool_close,
    m5_seek_call,
    m5_in_json,
    failed,
};

pub const NativeStream = struct {
    tpl: ChatTemplate = .inkling2,
    tools_enabled: bool = false,
    /// When true, emit incremental `tool_deltas` as tokens arrive instead of buffering until `finish()`.
    stream_tool_deltas: bool = false,
    /// True when the prompt entered structured framing (`<|message_model|>` for Inkling-2,
    /// `<|start|>assistant` for Muse Glimmer, or `<think>` for DeepSeek/Qwen/LFM3/Mistral).
    structured_active: bool = false,
    pending: std.ArrayList(u8) = .empty,
    /// Buffered tool payload bytes (single-stream tool block for qwen/dsml).
    tool_raw: std.ArrayList(u8) = .empty,
    /// Incremental tool-call streaming cursor/state (into `tool_raw`).
    inc_phase: IncToolPhase = .seek_tool,
    inc_cursor: usize = 0,
    inc_call_idx: usize = 0,
    inc_param_count: usize = 0,
    inc_val_started: bool = false,
    inc_param_streaming_str: bool = false,
    inc_call_open_pos: usize = 0,
    inc_resume_from: ?usize = null,
    inc_m5_depth: usize = 0,
    inc_m5_in_str: bool = false,
    inc_m5_esc: bool = false,
    streamed_call_count: usize = 0,
    inc_open_call: bool = false,
    inc_open_str: bool = false,
    /// Optional declared tool parameter schemas for schema-aware Qwen XML decoding.
    tool_schemas: []ToolSchema = &.{},
    inc_cur_fn_name: std.ArrayList(u8) = .empty,
    inc_cur_param_name: std.ArrayList(u8) = .empty,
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
                self.inc_phase = .m5_seek_call;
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
            .hy41 => {
                var rp = reasoning.Parser.initWithMarkers(
                    allocator,
                    true,
                    hy_think_open,
                    hy_think_close,
                    hy_toolcalls_open,
                    &.{hy_toolcall_open},
                );
                rp.tools_enabled = tools_enabled;
                if (std.mem.endsWith(u8, prompt_text, hy_think_open)) rp.startInReasoning();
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
        self.inc_cur_fn_name.deinit(allocator);
        self.inc_cur_param_name.deinit(allocator);
        freeToolSchemas(allocator, self.tool_schemas);
        self.tool_schemas = &.{};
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

    fn drainQwenToolDeltas(self: *NativeStream, allocator: std.mem.Allocator, req_id: u64, final: bool, deltas: *std.ArrayList(ToolCallDelta)) !void {
        const raw = self.tool_raw.items;
        while (true) {
            switch (self.inc_phase) {
                .failed => return,
                .seek_tool => {
                    while (self.inc_cursor < raw.len and isWs(raw[self.inc_cursor])) self.inc_cursor += 1;
                    if (self.inc_cursor >= raw.len) return;
                    const rem = raw[self.inc_cursor..];
                    if (std.mem.startsWith(u8, rem, qwen_tool_open)) {
                        self.inc_call_open_pos = self.inc_cursor;
                        self.inc_cursor += qwen_tool_open.len;
                        self.inc_phase = .seek_func;
                        continue;
                    }
                    if (!final and rem.len < qwen_tool_open.len and std.mem.startsWith(u8, qwen_tool_open, rem)) return;
                    // Skip prose between parallel `<tool_call>` blocks instead of dropping subsequent calls.
                    if (std.mem.indexOfPos(u8, raw, self.inc_cursor, qwen_tool_open)) |next_open| {
                        self.inc_cursor = next_open;
                        continue;
                    }
                    if (self.streamed_call_count == 0) self.inc_phase = .failed;
                    return;
                },
                .seek_func => {
                    while (self.inc_cursor < raw.len and isWs(raw[self.inc_cursor])) self.inc_cursor += 1;
                    if (self.inc_cursor >= raw.len) return;
                    const rem = raw[self.inc_cursor..];
                    if (std.mem.startsWith(u8, rem, qwen_func_prefix)) {
                        const gt = std.mem.indexOfScalar(u8, rem[qwen_func_prefix.len..], '>') orelse return;
                        const fn_name = std.mem.trim(u8, rem[qwen_func_prefix.len .. qwen_func_prefix.len + gt], " \t\r\n");
                        if (!isValidToolName(fn_name)) {
                            self.inc_phase = .failed;
                            return;
                        }
                        self.inc_cursor += qwen_func_prefix.len + gt + 1;
                        self.inc_cur_fn_name.clearRetainingCapacity();
                        try self.inc_cur_fn_name.appendSlice(allocator, fn_name);
                        self.inc_param_count = 0;
                        self.inc_open_call = true;
                        self.inc_open_str = false;
                        const id = try makeToolCallId(allocator, req_id, self.inc_call_idx);
                        defer allocator.free(id);
                        try pushToolDelta(allocator, deltas, self.inc_call_idx, id, fn_name, "{");
                        self.streamed_call_count += 1;
                        self.inc_phase = .in_func;
                        continue;
                    }
                    if (!final and rem.len < qwen_func_prefix.len and std.mem.startsWith(u8, qwen_func_prefix, rem)) return;
                    // JSON-inside-<tool_call> fallback handled by buffered finish() from this call onward.
                    self.inc_resume_from = self.inc_call_open_pos;
                    self.inc_phase = .failed;
                    return;
                },
                .in_func => {
                    while (self.inc_cursor < raw.len and isWs(raw[self.inc_cursor])) self.inc_cursor += 1;
                    if (self.inc_cursor >= raw.len) return;
                    const rem = raw[self.inc_cursor..];
                    if (std.mem.startsWith(u8, rem, qwen_func_close)) {
                        self.inc_cursor += qwen_func_close.len;
                        try pushToolDelta(allocator, deltas, self.inc_call_idx, null, null, "}");
                        self.inc_open_call = false;
                        self.inc_call_idx += 1;
                        self.inc_phase = .seek_tool_close;
                        continue;
                    }
                    if (std.mem.startsWith(u8, rem, qwen_param_prefix)) {
                        const gt = std.mem.indexOfScalar(u8, rem[qwen_param_prefix.len..], '>') orelse return;
                        const p_name = std.mem.trim(u8, rem[qwen_param_prefix.len .. qwen_param_prefix.len + gt], " \t\r\n");
                        if (p_name.len == 0) {
                            self.inc_phase = .failed;
                            return;
                        }
                        self.inc_cursor += qwen_param_prefix.len + gt + 1;
                        self.inc_cur_param_name.clearRetainingCapacity();
                        try self.inc_cur_param_name.appendSlice(allocator, p_name);
                        var hdr = std.ArrayList(u8).empty;
                        defer hdr.deinit(allocator);
                        if (self.inc_param_count > 0) try hdr.append(allocator, ',');
                        try appendJsonString(allocator, &hdr, p_name, false);
                        try hdr.append(allocator, ':');
                        self.inc_param_count += 1;
                        self.inc_val_started = false;
                        self.inc_param_streaming_str = false;
                        self.inc_open_str = false;
                        try pushToolDelta(allocator, deltas, self.inc_call_idx, null, null, hdr.items);
                        self.inc_phase = .in_param_val;
                        continue;
                    }
                    if (!final) {
                        if ((rem.len < qwen_func_close.len and std.mem.startsWith(u8, qwen_func_close, rem)) or
                            (rem.len < qwen_param_prefix.len and std.mem.startsWith(u8, qwen_param_prefix, rem)))
                            return;
                    }
                    return;
                },
                .in_param_val => {
                    if (!self.inc_val_started) {
                        if (self.inc_cursor >= raw.len) return;
                        if (raw[self.inc_cursor] == '\n') self.inc_cursor += 1;
                        self.inc_val_started = true;
                    }
                    const rem = raw[self.inc_cursor..];
                    if (rem.len == 0) return;
                    if (!self.inc_param_streaming_str) {
                        const p_schema = lookupParamSchemaType(self.tool_schemas, self.inc_cur_fn_name.items, self.inc_cur_param_name.items);
                        if (std.mem.indexOf(u8, rem, qwen_param_close)) |ci| {
                            var val = rem[0..ci];
                            if (val.len > 0 and val[val.len - 1] == '\n') val = val[0 .. val.len - 1];
                            var frag = std.ArrayList(u8).empty;
                            defer frag.deinit(allocator);
                            try appendTypedJsonParamWithOpts(allocator, &frag, val, false, p_schema, self.tpl == .qwen4);
                            try pushToolDelta(allocator, deltas, self.inc_call_idx, null, null, frag.items);
                            self.inc_open_str = false;
                            self.inc_cursor += ci + qwen_param_close.len;
                            self.inc_phase = .in_func;
                            continue;
                        }
                        if (final) {
                            var frag = std.ArrayList(u8).empty;
                            defer frag.deinit(allocator);
                            try appendTypedJsonParamWithOpts(allocator, &frag, rem, false, p_schema, self.tpl == .qwen4);
                            try pushToolDelta(allocator, deltas, self.inc_call_idx, null, null, frag.items);
                            self.inc_open_str = false;
                            self.inc_cursor = raw.len;
                            return;
                        }
                        // Decide whether this parameter can be a typed JSON value (`{`, `[`, `"`, number, bool, null)
                        // or (for Qwen4 only) Python literal (`True`, `False`, `None`). Schema `"string"` streams directly as string.
                        const trimmed_left = std.mem.trimStart(u8, rem, " \t\r\n");
                        if (trimmed_left.len == 0) return;
                        const c0 = trimmed_left[0];
                        // Ignore a trailing newline or partial `</parameter>` opener when testing keywords.
                        const kw_end = std.mem.indexOfAny(u8, trimmed_left, "\r\n<") orelse trimmed_left.len;
                        const kw_slice = std.mem.trimEnd(u8, trimmed_left[0..kw_end], " \t");
                        const kw_has_more = (kw_end < trimmed_left.len and trimmed_left[kw_end] != '<' and
                            std.mem.trimStart(u8, trimmed_left[kw_end..], " \t\r\n").len > 0 and
                            !std.mem.startsWith(u8, qwen_param_close, std.mem.trimStart(u8, trimmed_left[kw_end..], " \t\r\n")) and
                            !std.mem.startsWith(u8, std.mem.trimStart(u8, trimmed_left[kw_end..], " \t\r\n"), qwen_param_close));
                        const allow_py = (self.tpl == .qwen4);
                        const could_be_json_val = if (p_schema == .string) false else switch (c0) {
                            '{', '[', '"', '-', '0'...'9' => true,
                            't' => !kw_has_more and (std.mem.startsWith(u8, "true", kw_slice) or std.mem.eql(u8, kw_slice, "true")),
                            'T' => allow_py and !kw_has_more and (std.mem.startsWith(u8, "True", kw_slice) or std.mem.eql(u8, kw_slice, "True")),
                            'f' => !kw_has_more and (std.mem.startsWith(u8, "false", kw_slice) or std.mem.eql(u8, kw_slice, "false")),
                            'F' => allow_py and !kw_has_more and (std.mem.startsWith(u8, "False", kw_slice) or std.mem.eql(u8, kw_slice, "False")),
                            'n' => !kw_has_more and (std.mem.startsWith(u8, "null", kw_slice) or std.mem.eql(u8, kw_slice, "null")),
                            'N' => allow_py and !kw_has_more and (std.mem.startsWith(u8, "None", kw_slice) or std.mem.eql(u8, kw_slice, "None")),
                            else => false,
                        };
                        if (could_be_json_val) return;
                        // Definitely a plain string: emit opening quote and fall through to streaming escape loop.
                        self.inc_param_streaming_str = true;
                        self.inc_open_str = true;
                        try pushToolDelta(allocator, deltas, self.inc_call_idx, null, null, "\"");
                    }
                    if (std.mem.indexOf(u8, rem, qwen_param_close)) |ci| {
                        var val = rem[0..ci];
                        if (val.len > 0 and val[val.len - 1] == '\n') val = val[0 .. val.len - 1];
                        var frag = std.ArrayList(u8).empty;
                        defer frag.deinit(allocator);
                        try appendJsonEscapedContent(allocator, &frag, val);
                        try frag.append(allocator, '"');
                        try pushToolDelta(allocator, deltas, self.inc_call_idx, null, null, frag.items);
                        self.inc_open_str = false;
                        self.inc_param_streaming_str = false;
                        self.inc_cursor += ci + qwen_param_close.len;
                        self.inc_phase = .in_func;
                        continue;
                    }
                    if (final) {
                        var frag = std.ArrayList(u8).empty;
                        defer frag.deinit(allocator);
                        try appendJsonEscapedContent(allocator, &frag, rem);
                        try frag.append(allocator, '"');
                        try pushToolDelta(allocator, deltas, self.inc_call_idx, null, null, frag.items);
                        self.inc_open_str = false;
                        self.inc_param_streaming_str = false;
                        self.inc_cursor = raw.len;
                        return;
                    }
                    var hold = partialSuffixLen(rem, &.{ "\n" ++ qwen_param_close, qwen_param_close });
                    if (hold == 0 and rem[rem.len - 1] == '\n') hold = 1;
                    // Also keep one trailing `\n` held back if the next byte starts `</parameter>`.
                    if (hold < rem.len and rem[rem.len - hold - 1] == '\n') hold += 1;
                    const safe = rem.len - hold;
                    if (safe == 0) return;
                    var frag = std.ArrayList(u8).empty;
                    defer frag.deinit(allocator);
                    try appendJsonEscapedContent(allocator, &frag, rem[0..safe]);
                    try pushToolDelta(allocator, deltas, self.inc_call_idx, null, null, frag.items);
                    self.inc_cursor += safe;
                    return;
                },
                .seek_tool_close => {
                    while (self.inc_cursor < raw.len and isWs(raw[self.inc_cursor])) self.inc_cursor += 1;
                    if (self.inc_cursor >= raw.len) return;
                    const rem = raw[self.inc_cursor..];
                    if (std.mem.startsWith(u8, rem, qwen_tool_close)) {
                        self.inc_cursor += qwen_tool_close.len;
                        self.inc_phase = .seek_tool;
                        continue;
                    }
                    if (!final and rem.len < qwen_tool_close.len and std.mem.startsWith(u8, qwen_tool_close, rem)) return;
                    self.inc_phase = .seek_tool;
                    return;
                },
                else => return,
            }
        }
    }

    fn drainMistralToolDeltas(self: *NativeStream, allocator: std.mem.Allocator, req_id: u64, final: bool, deltas: *std.ArrayList(ToolCallDelta)) !void {
        _ = final;
        const raw = self.tool_raw.items;
        while (true) {
            switch (self.inc_phase) {
                .failed => return,
                .m5_seek_call => {
                    const hit = std.mem.indexOfPos(u8, raw, self.inc_cursor, mistral5_tools.tool_call_marker) orelse return;
                    const after_marker = hit + mistral5_tools.tool_call_marker.len;
                    const args_pos = std.mem.indexOfPos(u8, raw, after_marker, mistral5_tools.args_marker) orelse return;
                    var name_slice = std.mem.trim(u8, raw[after_marker..args_pos], " \t\r\n");
                    var explicit_id: ?[]const u8 = null;
                    if (std.mem.indexOf(u8, name_slice, mistral5_tools.call_id_marker)) |cid_pos| {
                        const id_val = std.mem.trim(u8, name_slice[cid_pos + mistral5_tools.call_id_marker.len ..], " \t\r\n");
                        if (id_val.len > 0) explicit_id = id_val;
                        name_slice = std.mem.trim(u8, name_slice[0..cid_pos], " \t\r\n");
                    }
                    if (!isValidToolName(name_slice)) {
                        self.inc_resume_from = hit;
                        self.inc_phase = .failed;
                        return;
                    }
                    const json_start_raw = args_pos + mistral5_tools.args_marker.len;
                    const json_ws_off = blk_ws: {
                        var k = json_start_raw;
                        while (k < raw.len and isWs(raw[k])) k += 1;
                        break :blk_ws k;
                    };
                    if (json_ws_off >= raw.len) return;
                    // Validate argument prefix BEFORE committing metadata:
                    // reject header forms like `[TOOL_CALLS]bash[ARGS]call_0[ARGS]{...}` cleanly
                    // so buffered `mistral5_tools.parseOutput` handles ID recovery.
                    if (raw[json_ws_off] != '{' and raw[json_ws_off] != '[') {
                        self.inc_resume_from = hit;
                        self.inc_phase = .failed;
                        return;
                    }
                    // Scan balanced JSON container and validate with strict JSON parse before publishing
                    // so trailing commas / invalid escapes / truncated objects fall back to buffered recovery.
                    var i = json_ws_off;
                    var depth: usize = 0;
                    var in_str = false;
                    var esc = false;
                    var closed = false;
                    while (i < raw.len) : (i += 1) {
                        const ch = raw[i];
                        if (in_str) {
                            if (esc) {
                                esc = false;
                            } else if (ch == '\\') {
                                esc = true;
                            } else if (ch == '"') {
                                in_str = false;
                            }
                            continue;
                        }
                        if (ch == '"') {
                            in_str = true;
                        } else if (ch == '{' or ch == '[') {
                            depth += 1;
                        } else if (ch == '}' or ch == ']') {
                            if (depth > 0) depth -= 1;
                            if (depth == 0) {
                                i += 1;
                                closed = true;
                                break;
                            }
                        }
                    }
                    if (!closed) return;
                    const candidate = raw[json_ws_off..i];
                    var arena = std.heap.ArenaAllocator.init(allocator);
                    defer arena.deinit();
                    _ = std.json.parseFromSlice(std.json.Value, arena.allocator(), candidate, .{ .parse_numbers = false }) catch {
                        // Invalid JSON (e.g. trailing comma or bad escape): hand off to buffered recovery!
                        self.inc_resume_from = hit;
                        self.inc_phase = .failed;
                        return;
                    };
                    const owned_gen_id: ?[]u8 = if (explicit_id == null) try makeToolCallId(allocator, req_id, self.inc_call_idx) else null;
                    defer if (owned_gen_id) |gid| allocator.free(gid);
                    const id = explicit_id orelse owned_gen_id.?;
                    try pushToolDelta(allocator, deltas, self.inc_call_idx, id, name_slice, candidate);
                    self.streamed_call_count += 1;
                    self.inc_call_idx += 1;
                    self.inc_cursor = i;
                    continue;
                },
                else => return,
            }
        }
    }

    fn drainToolDeltas(self: *NativeStream, allocator: std.mem.Allocator, req_id: u64, final: bool, deltas: *std.ArrayList(ToolCallDelta)) !void {
        if (!self.stream_tool_deltas or !self.tools_enabled or !self.tool_started) return;
        switch (Protocol.fromTemplate(self.tpl)) {
            .qwen_xml => try self.drainQwenToolDeltas(allocator, req_id, final, deltas),
            .mistral5 => try self.drainMistralToolDeltas(allocator, req_id, final, deltas),
            else => {},
        }
    }

    fn pushLinear(self: *NativeStream, allocator: std.mem.Allocator, piece: []const u8, final: bool, req_id: u64) !StreamSegments {
        var out = std.ArrayList(reasoning.Segment).empty;
        errdefer {
            for (out.items) |s| allocator.free(s.text);
            out.deinit(allocator);
        }
        var deltas = std.ArrayList(ToolCallDelta).empty;
        errdefer {
            for (deltas.items) |*td| td.deinit(allocator);
            deltas.deinit(allocator);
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
        try self.drainToolDeltas(allocator, req_id, final, &deltas);
        try self.recordSegments(allocator, out.items);
        return .{ .segments = try out.toOwnedSlice(allocator), .tool_deltas = try deltas.toOwnedSlice(allocator) };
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
        var call = (try parseInklingToolJson(allocator, req_id, self.inkling_calls.items.len, payload)) orelse {
            try pushSeg(allocator, out, .content, payload);
            return;
        };
        errdefer call.deinit(allocator);
        try self.inkling_calls.append(allocator, call);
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
                    const rel_end = recovery.findToolJsonEnd(rem[trim_start..], &inkling_end_markers);
                    if (rel_end) |rlen| {
                        const json_end = trim_start + rlen;
                        const after = rem[json_end..];
                        const close_hit = findAny(after, 0, &inkling_end_markers);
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
            .mistral5, .qwen_xml, .dsml, .hy41 => self.pushLinear(allocator, piece, false, req_id),
            .muse_atem => self.pushMuse(allocator, piece, false, req_id),
            .inkling2 => self.pushInkling(allocator, piece, false, req_id),
        };
    }

    /// Drain already-completed tool calls (used for Inkling/Muse when an earlier
    /// call finished before a later content stop sequence triggered).
    pub fn takeCompletedCalls(self: *NativeStream, allocator: std.mem.Allocator) ![]ToolCall {
        return switch (Protocol.fromTemplate(self.tpl)) {
            .muse_atem => if (self.muse_calls.items.len > 0) try self.muse_calls.toOwnedSlice(allocator) else try allocator.alloc(ToolCall, 0),
            .inkling2 => if (self.inkling_calls.items.len > 0) try self.inkling_calls.toOwnedSlice(allocator) else try allocator.alloc(ToolCall, 0),
            else => try allocator.alloc(ToolCall, 0),
        };
    }

    /// Finalizes the stream: flushes any pending text/reasoning segments and parses buffered tool calls.
    /// Ownership of returned `calls` transfers to caller (via `ParsedOutput`).
    pub fn finish(self: *NativeStream, allocator: std.mem.Allocator, req_id: u64) !struct {
        segments: StreamSegments,
        calls: []ToolCall,
    } {
        var segs = switch (Protocol.fromTemplate(self.tpl)) {
            .mistral5, .qwen_xml, .dsml, .hy41 => try self.pushLinear(allocator, "", true, req_id),
            .muse_atem => try self.pushMuse(allocator, "", true, req_id),
            .inkling2 => try self.pushInkling(allocator, "", true, req_id),
        };
        errdefer segs.deinit(allocator);

        var out_calls: []ToolCall = try allocator.alloc(ToolCall, 0);
        errdefer allocator.free(out_calls);

        switch (Protocol.fromTemplate(self.tpl)) {
            .mistral5, .qwen_xml, .dsml, .hy41 => {
                if (self.stream_tool_deltas and self.streamed_call_count > 0) {
                    // Close any truncated open string/object cleanly — EXCEPT when a parameter value
                    // was opened with zero value bytes emitted (preserve incomplete-XML rejection).
                    const qwen_pending_empty_val = (Protocol.fromTemplate(self.tpl) == .qwen_xml and
                        self.inc_phase == .in_param_val and !self.inc_param_streaming_str);
                    if ((self.inc_open_str or self.inc_open_call) and !qwen_pending_empty_val) {
                        var extra = std.ArrayList(ToolCallDelta).empty;
                        defer {
                            for (extra.items) |*td| td.deinit(allocator);
                            extra.deinit(allocator);
                        }
                        var closer_buf: [2]u8 = undefined;
                        var clen: usize = 0;
                        if (self.inc_open_str) {
                            closer_buf[clen] = '"';
                            clen += 1;
                            self.inc_open_str = false;
                        }
                        if (self.inc_open_call and Protocol.fromTemplate(self.tpl) == .qwen_xml) {
                            closer_buf[clen] = '}';
                            clen += 1;
                            self.inc_open_call = false;
                        }
                        if (clen > 0) {
                            try pushToolDelta(allocator, &extra, self.inc_call_idx, null, null, closer_buf[0..clen]);
                            var combined = std.ArrayList(ToolCallDelta).empty;
                            errdefer {
                                for (combined.items) |*td| td.deinit(allocator);
                                combined.deinit(allocator);
                            }
                            try combined.appendSlice(allocator, segs.tool_deltas);
                            allocator.free(segs.tool_deltas);
                            segs.tool_deltas = &.{};
                            try combined.appendSlice(allocator, extra.items);
                            extra.clearRetainingCapacity();
                            segs.tool_deltas = try combined.toOwnedSlice(allocator);
                        }
                    }
                    // Keep buffered fallback available for unstreamed trailing calls (e.g. mixed XML + JSON
                    // `<tool_call>` or Mistral-5 `[ARGS]call_0[ARGS]` / recovery tails).
                    if (self.inc_phase == .failed) {
                        const resume_off = self.inc_resume_from orelse self.inc_cursor;
                        if (resume_off < self.tool_raw.items.len) {
                            var parsed_tail = try parseOutputForTemplateWithSchemas(allocator, self.tpl, req_id, self.tool_raw.items[resume_off..], self.tool_schemas);
                            defer allocator.free(parsed_tail.content);
                            if (self.tools_enabled and parsed_tail.calls.len > 0) {
                                // Offset generated IDs so they never collide with already-streamed calls.
                                for (parsed_tail.calls, 0..) |*tc, j| {
                                    if (std.mem.startsWith(u8, tc.id, "call_")) {
                                        const new_id = try makeToolCallId(allocator, req_id, self.streamed_call_count + j);
                                        allocator.free(tc.id);
                                        tc.id = new_id;
                                    }
                                }
                                allocator.free(out_calls);
                                out_calls = parsed_tail.calls;
                                parsed_tail.calls = &.{};
                            } else {
                                for (parsed_tail.calls) |*tc| tc.deinit(allocator);
                                allocator.free(parsed_tail.calls);
                            }
                        }
                    }
                    self.tool_raw.clearRetainingCapacity();
                } else if (self.tool_raw.items.len > 0) {
                    var parsed = try parseOutputForTemplateWithSchemas(allocator, self.tpl, req_id, self.tool_raw.items, self.tool_schemas);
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
        try std.testing.expectEqualStrings("{\"path\":\"src/main.zig\",\"limit\":10}", res.calls[1].arguments);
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

test "tool_calls: unified JSON recovery across mistral5, qwen4/lfm3, inkling2, dsml, and muse_atem" {
    const allocator = std.testing.allocator;

    // 1. Mistral-5: invalid escape, half-quoted key, trailing comma, unterminated digit quote, valid strings, truncated EOF.
    {
        const cases = [_]struct { raw: []const u8, args: []const u8 }{
            .{ .raw = "[TOOL_CALLS]bash[ARGS]{\"command\":\"echo \\(foo)\"}", .args = "{\"command\":\"echo \\\\(foo)\"}" },
            .{ .raw = "[TOOL_CALLS]read[ARGS]{\"limit\":60,path\":\"/tmp/a\",}", .args = "{\"limit\":60,\"path\":\"/tmp/a\"}" },
            .{ .raw = "[TOOL_CALLS]bash[ARGS]{\"wait\": \"15}", .args = "{\"wait\": \"15\"}" },
            .{ .raw = "[TOOL_CALLS]bash[ARGS]{\"a\":\"15}\",\"b\":\"123,456\"}", .args = "{\"a\":\"15}\",\"b\":\"123,456\"}" },
        };
        for (cases) |tc| {
            var p = try parseOutputForTemplate(allocator, .mistral5, 1, tc.raw);
            defer p.deinit(allocator);
            try std.testing.expectEqual(@as(usize, 1), p.calls.len);
            try std.testing.expectEqualStrings(tc.args, p.calls[0].arguments);
        }
        var trunc = try parseOutputForTemplate(allocator, .mistral5, 2, "[TOOL_CALLS]bash[ARGS]{\"wait\": \"15");
        defer trunc.deinit(allocator);
        try std.testing.expectEqual(@as(usize, 0), trunc.calls.len);
    }

    // 2. Qwen4 (chatml) & LFM3: JSON-inside-<tool_call> fallback + valid marker string + truncated EOF rejection.
    for ([_]ChatTemplate{ .chatml, .lfm3 }) |tpl| {
        const cases = [_]struct { raw: []const u8, args: []const u8 }{
            .{ .raw = "<tool_call>{\"name\":\"bash\",\"arguments\":{\"command\":\"ls\"}}</tool_call>", .args = "{\"command\":\"ls\"}" },
            .{ .raw = "<tool_call>{\"name\":\"bash\",\"arguments\":{\"command\":\"echo \\(x)\"}}</tool_call>", .args = "{\"command\":\"echo \\\\(x)\"}" },
            .{ .raw = "<tool_call>{\"name\":\"read\",arguments\":{limit\":20,\"path\":\"a\",}}</tool_call>", .args = "{\"limit\":20,\"path\":\"a\"}" },
            .{ .raw = "<tool_call>{\"name\":\"bash\",\"arguments\":{\"wait\":\"15}}</tool_call>", .args = "{\"wait\":\"15\"}" },
            .{ .raw = "<tool_call>{\"name\":\"bash\",\"arguments\":{\"wait\":\"15,\"tail\":\"x\"}}</tool_call>", .args = "{\"wait\":\"15\",\"tail\":\"x\"}" },
            .{ .raw = "<tool_call>{\"name\":\"bash\",\"arguments\":{\"a\":\"15}\",\"b\":\"123,456\"}}</tool_call>", .args = "{\"a\":\"15}\",\"b\":\"123,456\"}" },
            .{ .raw = "<tool_call>{\"name\":\"bash\",\"arguments\":{\"cmd\":\"15}</tool_call>\"}}</tool_call>", .args = "{\"cmd\":\"15}</tool_call>\"}" },
            .{ .raw = "<tool_call>{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"ls\\\",}\"}</tool_call>", .args = "{\"command\":\"ls\"}" },
        };
        for (cases) |tc| {
            var p = try parseOutputForTemplate(allocator, tpl, 3, tc.raw);
            defer p.deinit(allocator);
            try std.testing.expectEqual(@as(usize, 1), p.calls.len);
            try std.testing.expectEqualStrings(tc.args, p.calls[0].arguments);
        }

        const truncated = [_][]const u8{
            "<tool_call>{\"name\":\"bash\",\"arguments\":{\"wait\":\"15",
            "<tool_call>{\"name\":\"bash\",\"arguments\":{\"wait\":\"15}</tool_call>",
            "<tool_call>{\"name\":\"bash\",\"arguments\":{\"command\":\"ls\"}}",
            "<tool_call>{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"ls\"}</tool_call>",
        };
        for (truncated) |bad| {
            var p = try parseOutputForTemplate(allocator, tpl, 4, bad);
            defer p.deinit(allocator);
            try std.testing.expectEqual(@as(usize, 0), p.calls.len);
            try std.testing.expectEqualStrings(bad, p.content);
        }
    }

    // 3. Inkling-2: args/arguments aliases, invalid escape, half-quoted key, trailing comma, unterminated digit quote, valid strings, streaming & EOF rejection.
    {
        const cases = [_]struct { raw: []const u8, args: []const u8 }{
            .{ .raw = "bash<|content_invoke_tool_json|>{\"args\":{\"command\":\"echo \\(hi)\"},\"name\":\"bash\"}<|end_message|>", .args = "{\"command\":\"echo \\\\(hi)\"}" },
            .{ .raw = "bash<|content_invoke_tool_json|>{args\":{limit\":5,\"path\":\"x\",},\"name\":\"bash\"}<|end_message|>", .args = "{\"limit\":5,\"path\":\"x\"}" },
            .{ .raw = "bash<|content_invoke_tool_json|>{\"args\":{\"wait\":\"15},\"name\":\"bash\"}<|end_message|>", .args = "{\"wait\":\"15\"}" },
            .{ .raw = "bash<|content_invoke_tool_json|>{\"name\":\"bash\",\"arguments\":{\"wait\":\"15}}<|end_message|>", .args = "{\"wait\":\"15\"}" },
            .{ .raw = "bash<|content_invoke_tool_json|>{\"args\":{\"a\":\"15}\",\"b\":\"123,456\"},\"name\":\"bash\"}<|end_message|>", .args = "{\"a\":\"15}\",\"b\":\"123,456\"}" },
        };
        for (cases) |tc| {
            var p = try parseOutputForTemplate(allocator, .inkling2, 5, tc.raw);
            defer p.deinit(allocator);
            try std.testing.expectEqual(@as(usize, 1), p.calls.len);
            try std.testing.expectEqualStrings(tc.args, p.calls[0].arguments);

            const sr = try runChunked(allocator, .inkling2, true, "<|message_model|>", tc.raw, 3);
            defer freeChunked(allocator, sr);
            try std.testing.expectEqual(@as(usize, 1), sr.calls.len);
            try std.testing.expectEqualStrings(tc.args, sr.calls[0].arguments);
        }

        const truncated = [_][]const u8{
            "bash<|content_invoke_tool_json|>{\"args\":{\"wait\":\"15",
            "bash<|content_invoke_tool_json|>{\"args\":{\"wait\":\"15}<|end_message|>",
            "bash<|content_invoke_tool_json|>{\"name\":\"bash\",\"args\":{\"wait\":\"15}<|end_message|>",
        };
        for (truncated) |bad| {
            var p = try parseOutputForTemplate(allocator, .inkling2, 6, bad);
            defer p.deinit(allocator);
            try std.testing.expectEqual(@as(usize, 0), p.calls.len);
            try std.testing.expectEqualStrings(bad, p.content);

            const sr = try runChunked(allocator, .inkling2, true, "<|message_model|>", bad, 2);
            defer freeChunked(allocator, sr);
            try std.testing.expectEqual(@as(usize, 0), sr.calls.len);
        }

        // Valid string containing `15}<|end_message|>` streams intact without premature close.
        const valid_with_marker = "bash<|content_invoke_tool_json|>{\"args\":{\"cmd\":\"15}<|end_message|>\"},\"name\":\"bash\"}<|end_message|>";
        const sr_valid = try runChunked(allocator, .inkling2, true, "<|message_model|>", valid_with_marker, 5);
        defer freeChunked(allocator, sr_valid);
        try std.testing.expectEqual(@as(usize, 1), sr_valid.calls.len);
        try std.testing.expectEqualStrings("{\"cmd\":\"15}<|end_message|>\"}", sr_valid.calls[0].arguments);
    }

    // 4. DeepSeek-V4.1 (DSML): structured param recovery when string="false"; string="true" and truncated EOF remain strings.
    {
        const raw =
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"tool\">" ++
            "<｜DSML｜ parameter name=\"esc\" string=\"false\">{\"command\":\"echo \\(x)\"}</｜DSML｜ parameter>" ++
            "<｜DSML｜ parameter name=\"half\" string=\"false\">{limit\":10,}</｜DSML｜ parameter>" ++
            "<｜DSML｜ parameter name=\"digit\" string=\"false\">{\"wait\":\"15}</｜DSML｜ parameter>" ++
            "<｜DSML｜ parameter name=\"kept\" string=\"false\">{\"a\":\"15}\",\"b\":\"123,456\"}</｜DSML｜ parameter>" ++
            "<｜DSML｜ parameter name=\"forced\" string=\"true\">{\"a\":1,}</｜DSML｜ parameter>" ++
            "<｜DSML｜ parameter name=\"plain\" string=\"false\">123,456</｜DSML｜ parameter>" ++
            "<｜DSML｜ parameter name=\"trunc\" string=\"false\">{\"wait\":\"15</｜DSML｜ parameter>" ++
            "</｜DSML｜ invoke></｜DSML｜ calls>";
        var p = try parseOutputForTemplate(allocator, .deepseek41, 7, raw);
        defer p.deinit(allocator);
        try std.testing.expectEqual(@as(usize, 1), p.calls.len);
        try std.testing.expectEqualStrings(
            "{\"esc\":{\"command\":\"echo \\\\(x)\"},\"half\":{\"limit\":10},\"digit\":{\"wait\":\"15\"},\"kept\":{\"a\":\"15}\",\"b\":\"123,456\"},\"forced\":\"{\\\"a\\\":1,}\",\"plain\":\"123,456\",\"trunc\":\"{\\\"wait\\\":\\\"15\"}",
            p.calls[0].arguments,
        );
    }

    // 5. Muse Glimmer (ATEM): structured param recovery; plain strings and truncated EOF remain strings.
    {
        const raw =
            "<atem:function_calls><atem:invoke name=\"tool\">" ++
            "<atem:parameter name=\"esc\">{\"command\":\"echo \\(x)\"}</atem:parameter>" ++
            "<atem:parameter name=\"half\">{limit\":10,}</atem:parameter>" ++
            "<atem:parameter name=\"digit\">{\"wait\":\"15}</atem:parameter>" ++
            "<atem:parameter name=\"kept\">{\"a\":\"15}\",\"b\":\"123,456\"}</atem:parameter>" ++
            "<atem:parameter name=\"plain\">123,456</atem:parameter>" ++
            "<atem:parameter name=\"trunc\">{\"wait\":\"15</atem:parameter>" ++
            "</atem:invoke></atem:function_calls>";
        var p = try parseOutputForTemplate(allocator, .muse_glimmer, 8, raw);
        defer p.deinit(allocator);
        try std.testing.expectEqual(@as(usize, 1), p.calls.len);
        try std.testing.expectEqualStrings(
            "{\"esc\":{\"command\":\"echo \\\\(x)\"},\"half\":{\"limit\":10},\"digit\":{\"wait\":\"15\"},\"kept\":{\"a\":\"15}\",\"b\":\"123,456\"},\"plain\":\"123,456\",\"trunc\":\"{\\\"wait\\\":\\\"15\"}",
            p.calls[0].arguments,
        );
    }
}

test {
    std.testing.refAllDecls(recovery);
}

test "incremental tool-call streaming emits multi-chunk and parallel valid JSON deltas" {
    const allocator = std.testing.allocator;

    // 1. Qwen XML multi-chunk + parallel tool calls.
    const qwen_raw =
        "<think>plan</think>Working.\n" ++
        "<tool_call>\n<function=edit>\n<parameter=path>\nsrc/a.zig\n</parameter>\n<parameter=content>\nline1\nline2\n</parameter>\n</function>\n</tool_call>\n" ++
        "<tool_call>\n<function=bash>\n<parameter=command>\nzig build test\n</parameter>\n</function>\n</tool_call>";

    var ns = NativeStream.init(allocator, .chatml, true, "", false);
    defer ns.deinit(allocator);
    ns.stream_tool_deltas = true;

    var args_acc = [2]std.ArrayList(u8){ .empty, .empty };
    defer for (&args_acc) |*a| a.deinit(allocator);
    var seen_names = [2][]u8{ &.{}, &.{} };
    defer for (seen_names) |n| if (n.len > 0) allocator.free(n);
    var delta_events: usize = 0;

    var pos: usize = 0;
    while (pos < qwen_raw.len) : (pos += 5) {
        const end = @min(pos + 5, qwen_raw.len);
        var segs = try ns.push(allocator, 77, qwen_raw[pos..end]);
        defer segs.deinit(allocator);
        for (segs.tool_deltas) |td| {
            delta_events += 1;
            if (td.name.len > 0) seen_names[td.index] = try allocator.dupe(u8, td.name);
            try args_acc[td.index].appendSlice(allocator, td.arguments_delta);
        }
    }
    var fin = try ns.finish(allocator, 77);
    defer {
        fin.segments.deinit(allocator);
        for (fin.calls) |*c| c.deinit(allocator);
        allocator.free(fin.calls);
    }
    for (fin.segments.tool_deltas) |td| {
        delta_events += 1;
        if (td.name.len > 0) seen_names[td.index] = try allocator.dupe(u8, td.name);
        try args_acc[td.index].appendSlice(allocator, td.arguments_delta);
    }
    // Must have streamed incrementally (many chunks, not 1 buffered chunk at finish) and not duplicated in fin.calls.
    try std.testing.expect(delta_events >= 6);
    try std.testing.expectEqual(@as(usize, 0), fin.calls.len);
    try std.testing.expectEqual(@as(usize, 2), ns.streamed_call_count);
    try std.testing.expectEqualStrings("edit", seen_names[0]);
    try std.testing.expectEqualStrings("bash", seen_names[1]);
    try std.testing.expectEqualStrings("{\"path\":\"src/a.zig\",\"content\":\"line1\\nline2\"}", args_acc[0].items);
    try std.testing.expectEqualStrings("{\"command\":\"zig build test\"}", args_acc[1].items);
    const p0 = try std.json.parseFromSlice(std.json.Value, allocator, args_acc[0].items, .{});
    defer p0.deinit();
    const p1 = try std.json.parseFromSlice(std.json.Value, allocator, args_acc[1].items, .{});
    defer p1.deinit();

    // 2. Mistral 5 incremental JSON streaming (multi-chunk + parallel).
    const m5_raw = "[TOOL_CALLS]read[ARGS]{\"path\":\"foo.txt\"}[TOOL_CALLS]bash[ARGS]{\"cmd\":\"ls\"}";
    var ms = NativeStream.init(allocator, .mistral5, true, "", false);
    defer ms.deinit(allocator);
    ms.stream_tool_deltas = true;
    var m_acc = [2]std.ArrayList(u8){ .empty, .empty };
    defer for (&m_acc) |*a| a.deinit(allocator);
    var m_events: usize = 0;
    pos = 0;
    while (pos < m5_raw.len) : (pos += 4) {
        const end = @min(pos + 4, m5_raw.len);
        var segs = try ms.push(allocator, 88, m5_raw[pos..end]);
        defer segs.deinit(allocator);
        for (segs.tool_deltas) |td| {
            m_events += 1;
            try m_acc[td.index].appendSlice(allocator, td.arguments_delta);
        }
    }
    var mfin = try ms.finish(allocator, 88);
    defer {
        mfin.segments.deinit(allocator);
        for (mfin.calls) |*c| c.deinit(allocator);
        allocator.free(mfin.calls);
    }
    try std.testing.expectEqualStrings("{\"path\":\"foo.txt\"}", m_acc[0].items);
    try std.testing.expectEqualStrings("{\"cmd\":\"ls\"}", m_acc[1].items);
    try std.testing.expect(m_events >= 2);
}

test "Commit 5: Hy4.1 native :opensource template parsing and streaming round-trip" {
    const allocator = std.testing.allocator;
    try std.testing.expectEqual(Protocol.hy41, Protocol.fromTemplate(.hy41));
    try std.testing.expect(isSpecialTokenAllowed(.hy41, hy_think_open));
    try std.testing.expect(isSpecialTokenAllowed(.hy41, hy_toolcalls_open));
    try std.testing.expect(isSpecialTokenAllowed(.hy41, hy_argkey_open));
    try std.testing.expect(!isSpecialTokenAllowed(.hy41, hy_end));

    const sample =
        "plan</think:opensource>Checking.\n" ++
        hy_toolcalls_open ++
        hy_toolcall_open ++ "bash" ++
        hy_argkey_open ++ "command" ++ hy_argkey_close ++
        hy_argvalue_open ++ "uname -a" ++ hy_argvalue_close ++
        hy_argkey_open ++ "timeout" ++ hy_argkey_close ++
        hy_argvalue_open ++ "30" ++ hy_argvalue_close ++
        hy_toolcall_close ++
        hy_toolcall_open ++ "read" ++
        hy_argkey_open ++ "path" ++ hy_argkey_close ++
        hy_argvalue_open ++ "src/main.zig" ++ hy_argvalue_close ++
        hy_toolcall_close ++
        hy_toolcalls_close;

    const res = try runChunked(allocator, .hy41, true, hy_start ++ "assistant" ++ hy_middle ++ hy_think_open, sample, 7);
    defer freeChunked(allocator, res);
    try std.testing.expectEqualStrings("plan", res.reasoning);
    try std.testing.expectEqualStrings("Checking.\n", res.content);
    try std.testing.expectEqual(@as(usize, 2), res.calls.len);
    try std.testing.expectEqualStrings("bash", res.calls[0].name);
    try std.testing.expectEqualStrings("{\"command\":\"uname -a\",\"timeout\":30}", res.calls[0].arguments);
    try std.testing.expectEqualStrings("read", res.calls[1].name);
    try std.testing.expectEqualStrings("{\"path\":\"src/main.zig\"}", res.calls[1].arguments);
}

test "streamed Qwen XML arguments preserve typed JSON values matching appendTypedJsonParam" {
    const allocator = std.testing.allocator;
    const raw =
        "<tool_call>\n<function=deploy>\n" ++
        "<parameter=count>\n42\n</parameter>\n" ++
        "<parameter=flag>\ntrue\n</parameter>\n" ++
        "<parameter=empty>\nnull\n</parameter>\n" ++
        "<parameter=obj>\n{\"a\":1}\n</parameter>\n" ++
        "<parameter=arr>\n[1,2]\n</parameter>\n" ++
        "<parameter=text>\nsrc/main.zig\n</parameter>\n" ++
        "<parameter=word>\ntrue story\n</parameter>\n" ++
        "</function>\n</tool_call>";

    var ns = NativeStream.init(allocator, .chatml, true, "", false);
    defer ns.deinit(allocator);
    ns.stream_tool_deltas = true;

    var args_acc = std.ArrayList(u8).empty;
    defer args_acc.deinit(allocator);
    var pos: usize = 0;
    while (pos < raw.len) : (pos += 5) {
        const end = @min(pos + 5, raw.len);
        var segs = try ns.push(allocator, 91, raw[pos..end]);
        defer segs.deinit(allocator);
        for (segs.tool_deltas) |td| try args_acc.appendSlice(allocator, td.arguments_delta);
    }
    var fin = try ns.finish(allocator, 91);
    defer {
        fin.segments.deinit(allocator);
        for (fin.calls) |*c| c.deinit(allocator);
        allocator.free(fin.calls);
    }
    for (fin.segments.tool_deltas) |td| try args_acc.appendSlice(allocator, td.arguments_delta);

    try std.testing.expectEqualStrings(
        "{\"count\":42,\"flag\":true,\"empty\":null,\"obj\":{\"a\":1},\"arr\":[1,2],\"text\":\"src/main.zig\",\"word\":\"true story\"}",
        args_acc.items,
    );
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, args_acc.items, .{});
    defer parsed.deinit();
    const o = parsed.value.object;
    try std.testing.expectEqual(@as(i64, 42), o.get("count").?.integer);
    try std.testing.expect(o.get("flag").?.bool);
    try std.testing.expect(o.get("empty").? == .null);
    try std.testing.expectEqual(@as(i64, 1), o.get("obj").?.object.get("a").?.integer);
    try std.testing.expectEqual(@as(usize, 2), o.get("arr").?.array.items.len);
    try std.testing.expectEqualStrings("src/main.zig", o.get("text").?.string);
    try std.testing.expectEqualStrings("true story", o.get("word").?.string);

    // Buffered Qwen XML matches incremental streaming types identically!
    var buffered = try parseOutputForTemplate(allocator, .chatml, 91, raw);
    defer buffered.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 1), buffered.calls.len);
    try std.testing.expectEqualStrings(args_acc.items, buffered.calls[0].arguments);

    // Mixed Qwen XML + JSON fallback preserves trailing unstreamed call without duplicating call 0.
    const mixed_raw = "<tool_call>\n<function=f>\n</function>\n</tool_call><tool_call>{\"name\":\"g\",\"arguments\":{\"k\":1}}</tool_call>";
    var mns = NativeStream.init(allocator, .chatml, true, "", false);
    defer mns.deinit(allocator);
    mns.stream_tool_deltas = true;
    var seg_mix = try mns.push(allocator, 92, mixed_raw);
    defer seg_mix.deinit(allocator);
    var fin_mix = try mns.finish(allocator, 92);
    defer {
        fin_mix.segments.deinit(allocator);
        for (fin_mix.calls) |*c| c.deinit(allocator);
        allocator.free(fin_mix.calls);
    }
    try std.testing.expectEqual(@as(usize, 1), mns.streamed_call_count);
    try std.testing.expectEqual(@as(usize, 1), fin_mix.calls.len);
    try std.testing.expectEqualStrings("g", fin_mix.calls[0].name);
    try std.testing.expectEqualStrings("{\"k\":1}", fin_mix.calls[0].arguments);

    // Mistral-5 `[ARGS]call_0[ARGS]{...}` header form and trailing-comma recovery fall back cleanly.
    const m5_cid = "[TOOL_CALLS]bash[ARGS]call_0[ARGS]{\"command\":\"ls\"}";
    var m5s = NativeStream.init(allocator, .mistral5, true, "", false);
    defer m5s.deinit(allocator);
    m5s.stream_tool_deltas = true;
    var m5_seg = try m5s.push(allocator, 93, m5_cid);
    defer m5_seg.deinit(allocator);
    var m5_fin = try m5s.finish(allocator, 93);
    defer {
        m5_fin.segments.deinit(allocator);
        for (m5_fin.calls) |*c| c.deinit(allocator);
        allocator.free(m5_fin.calls);
    }
    try std.testing.expectEqual(@as(usize, 0), m5s.streamed_call_count);
    try std.testing.expectEqual(@as(usize, 1), m5_fin.calls.len);
    try std.testing.expectEqualStrings("call_0", m5_fin.calls[0].id);
    try std.testing.expectEqualStrings("{\"command\":\"ls\"}", m5_fin.calls[0].arguments);

    const m5_rec = "[TOOL_CALLS]f[ARGS]{\"x\":1,}";
    var m5r = NativeStream.init(allocator, .mistral5, true, "", false);
    defer m5r.deinit(allocator);
    m5r.stream_tool_deltas = true;
    var m5r_seg = try m5r.push(allocator, 94, m5_rec);
    defer m5r_seg.deinit(allocator);
    var m5r_fin = try m5r.finish(allocator, 94);
    defer {
        m5r_fin.segments.deinit(allocator);
        for (m5r_fin.calls) |*c| c.deinit(allocator);
        allocator.free(m5r_fin.calls);
    }
    try std.testing.expectEqual(@as(usize, 0), m5r.streamed_call_count);
    try std.testing.expectEqual(@as(usize, 1), m5r_fin.calls.len);
    try std.testing.expectEqualStrings("{\"x\":1}", m5r_fin.calls[0].arguments);

    // Truncated parameter with no value bytes does not emit invalid `{"p":}`.
    const trunc_qwen = "<tool_call><function=f><parameter=p>";
    var tns = NativeStream.init(allocator, .chatml, true, "", false);
    defer tns.deinit(allocator);
    tns.stream_tool_deltas = true;
    var t_acc = std.ArrayList(u8).empty;
    defer t_acc.deinit(allocator);
    var t_seg = try tns.push(allocator, 95, trunc_qwen);
    defer t_seg.deinit(allocator);
    for (t_seg.tool_deltas) |td| try t_acc.appendSlice(allocator, td.arguments_delta);
    var t_fin = try tns.finish(allocator, 95);
    defer {
        t_fin.segments.deinit(allocator);
        for (t_fin.calls) |*c| c.deinit(allocator);
        allocator.free(t_fin.calls);
    }
    for (t_fin.segments.tool_deltas) |td| try t_acc.appendSlice(allocator, td.arguments_delta);
    try std.testing.expect(std.mem.indexOf(u8, t_acc.items, "{\"p\":}") == null);
}

test "qwen4 BFCL schema-aware param decoding, Python literals, string preservation, and multi-call prose skipping" {
    const allocator = std.testing.allocator;
    const tools_json =
        \\[
        \\  {"type":"function","function":{"name":"math.factorial","parameters":{"type":"dict","properties":{"number":{"type":"integer"}}}}},
        \\  {"type":"function","function":{"name":"plot_3d","parameters":{"type":"object","properties":{"model_3d":{"type":"boolean"}}}}},
        \\  {"type":"function","function":{"name":"imdb.filter","parameters":{"type":"object","properties":{"show_list":{"type":"array","items":{"type":"string"}},"sort_by_rating":{"type":"boolean"}}}}},
        \\  {"type":"function","function":{"name":"sum_multiples","parameters":{"type":"object","properties":{"multiples":{"type":"array","items":{"type":"integer"}}}}}},
        \\  {"type":"function","function":{"name":"lookup_zip","parameters":{"type":"object","properties":{"zip":{"type":"string"}}}}}
        \\]
    ;
    const parsed_tools = try std.json.parseFromSlice(std.json.Value, allocator, tools_json, .{ .parse_numbers = false });
    defer parsed_tools.deinit();
    const schemas = try extractToolSchemas(allocator, parsed_tools.value);
    defer freeToolSchemas(allocator, schemas);

    // 1. simple_python_1: raw integer AND JSON-quoted "5" both decode as integer 5
    {
        const raw = "<tool_call>\n<function=math.factorial>\n<parameter=number>\n\"5\"\n</parameter>\n</function>\n</tool_call>";
        var out = try parseOutputForTemplateWithSchemas(allocator, .qwen4, 1, raw, schemas);
        defer out.deinit(allocator);
        try std.testing.expectEqual(@as(usize, 1), out.calls.len);
        try std.testing.expectEqualStrings("{\"number\":5}", out.calls[0].arguments);
    }
    // 1b. Exact integer coercion: 9007199254740993.0 stays exact (no f64 rounding), 1e100 does not trap
    {
        const raw_big = "<tool_call>\n<function=math.factorial>\n<parameter=number>\n9007199254740993.0\n</parameter>\n</function>\n</tool_call>";
        var out_big = try parseOutputForTemplateWithSchemas(allocator, .qwen4, 10, raw_big, schemas);
        defer out_big.deinit(allocator);
        try std.testing.expectEqual(@as(usize, 1), out_big.calls.len);
        try std.testing.expectEqualStrings("{\"number\":9007199254740993}", out_big.calls[0].arguments);

        const raw_huge = "<tool_call>\n<function=math.factorial>\n<parameter=number>\n1e100\n</parameter>\n</function>\n</tool_call>";
        var out_huge = try parseOutputForTemplateWithSchemas(allocator, .qwen4, 11, raw_huge, schemas);
        defer out_huge.deinit(allocator);
        try std.testing.expectEqual(@as(usize, 1), out_huge.calls.len);
        try std.testing.expectEqualStrings("{\"number\":\"1e100\"}", out_huge.calls[0].arguments);

        const raw_dec = "<tool_call>\n<function=math.factorial>\n<parameter=number>\n\"-12.00\"\n</parameter>\n</function>\n</tool_call>";
        var out_dec = try parseOutputForTemplateWithSchemas(allocator, .qwen4, 12, raw_dec, schemas);
        defer out_dec.deinit(allocator);
        try std.testing.expectEqual(@as(usize, 1), out_dec.calls.len);
        try std.testing.expectEqualStrings("{\"number\":-12}", out_dec.calls[0].arguments);

        const raw_exp = "<tool_call>\n<function=math.factorial>\n<parameter=number>\n1e3\n</parameter>\n</function>\n</tool_call>";
        var out_exp = try parseOutputForTemplateWithSchemas(allocator, .qwen4, 13, raw_exp, schemas);
        defer out_exp.deinit(allocator);
        try std.testing.expectEqual(@as(usize, 1), out_exp.calls.len);
        try std.testing.expectEqualStrings("{\"number\":1000}", out_exp.calls[0].arguments);

        try std.testing.expectEqual(@as(?i64, 125), parseExactJsonInt("1.25e2"));
        try std.testing.expectEqual(@as(?i64, 1), parseExactJsonInt("100e-2"));
        try std.testing.expectEqual(@as(?i64, 9007199254740993), parseExactJsonInt("9.007199254740993e15"));
        try std.testing.expectEqual(@as(?i64, std.math.minInt(i64)), parseExactJsonInt("-9223372036854775808.0e0"));
        try std.testing.expectEqual(@as(?i64, null), parseExactJsonInt("1.5e0"));
        try std.testing.expectEqual(@as(?i64, null), parseExactJsonInt("12e-1"));
        try std.testing.expectEqual(@as(?i64, null), parseExactJsonInt("9223372036854775808"));
        try std.testing.expectEqual(@as(?i64, null), parseExactJsonInt("1e100"));
    }
    // 2. parallel_3: 3 calls with Python True + prose between calls
    {
        const raw =
            "<tool_call>\n<function=plot_3d>\n<parameter=model_3d>\nTrue\n</parameter>\n</function>\n</tool_call>\n" ++
            "Now calling the second one:\n" ++
            "<tool_call>\n<function=plot_3d>\n<parameter=model_3d>\ntrue\n</parameter>\n</function>\n</tool_call>\n" ++
            "And finally the third:\n" ++
            "<tool_call>\n<function=plot_3d>\n<parameter=model_3d>\nTrue\n</parameter>\n</function>\n</tool_call>";
        var out = try parseOutputForTemplateWithSchemas(allocator, .qwen4, 2, raw, schemas);
        defer out.deinit(allocator);
        try std.testing.expectEqual(@as(usize, 3), out.calls.len);
        for (out.calls) |c| {
            try std.testing.expectEqualStrings("{\"model_3d\":true}", c.arguments);
        }
    }
    // 3. parallel_5: single-quoted Python list + Python True
    {
        const raw = "<tool_call>\n<function=imdb.filter>\n<parameter=show_list>\n['Friends']\n</parameter>\n<parameter=sort_by_rating>\nTrue\n</parameter>\n</function>\n</tool_call>";
        var out = try parseOutputForTemplateWithSchemas(allocator, .qwen4, 3, raw, schemas);
        defer out.deinit(allocator);
        try std.testing.expectEqual(@as(usize, 1), out.calls.len);
        try std.testing.expectEqualStrings("{\"show_list\":[\"Friends\"],\"sort_by_rating\":true}", out.calls[0].arguments);
    }
    // 4. parallel_multiple_0: array literal [3, 5] AND quoted "[3, 5]"
    {
        const raw = "<tool_call>\n<function=sum_multiples>\n<parameter=multiples>\n\"[3, 5]\"\n</parameter>\n</function>\n</tool_call>";
        var out = try parseOutputForTemplateWithSchemas(allocator, .qwen4, 4, raw, schemas);
        defer out.deinit(allocator);
        try std.testing.expectEqual(@as(usize, 1), out.calls.len);
        try std.testing.expectEqualStrings("{\"multiples\":[3, 5]}", out.calls[0].arguments);
    }
    // 5. string schema MUST preserve "02138" as string (no integer coercion)
    {
        const raw = "<tool_call>\n<function=lookup_zip>\n<parameter=zip>\n02138\n</parameter>\n</function>\n</tool_call>";
        var out = try parseOutputForTemplateWithSchemas(allocator, .qwen4, 5, raw, schemas);
        defer out.deinit(allocator);
        try std.testing.expectEqual(@as(usize, 1), out.calls.len);
        try std.testing.expectEqualStrings("{\"zip\":\"02138\"}", out.calls[0].arguments);
    }
    // 6. Streaming NativeStream handles Python True + prose between parallel calls
    {
        const raw =
            "<tool_call>\n<function=plot_3d>\n<parameter=model_3d>\nTrue\n</parameter>\n</function>\n</tool_call>\n" ++
            "Next:\n" ++
            "<tool_call>\n<function=plot_3d>\n<parameter=model_3d>\nTrue\n</parameter>\n</function>\n</tool_call>";
        var ns = NativeStream.init(allocator, .qwen4, true, "", false);
        defer ns.deinit(allocator);
        ns.stream_tool_deltas = true;
        ns.tool_schemas = try extractToolSchemas(allocator, parsed_tools.value);
        var names = std.ArrayList([]const u8).empty;
        defer {
            for (names.items) |n| allocator.free(n);
            names.deinit(allocator);
        }
        var args = std.ArrayList(u8).empty;
        defer args.deinit(allocator);
        var i: usize = 0;
        while (i < raw.len) : (i += 5) {
            const end = @min(i + 5, raw.len);
            var seg = try ns.push(allocator, 6, raw[i..end]);
            defer seg.deinit(allocator);
            for (seg.tool_deltas) |td| {
                if (td.name.len > 0) try names.append(allocator, try allocator.dupe(u8, td.name));
                try args.appendSlice(allocator, td.arguments_delta);
            }
        }
        var fin = try ns.finish(allocator, 6);
        defer {
            fin.segments.deinit(allocator);
            for (fin.calls) |*c| c.deinit(allocator);
            allocator.free(fin.calls);
        }
        for (fin.segments.tool_deltas) |td| {
            if (td.name.len > 0) try names.append(allocator, try allocator.dupe(u8, td.name));
            try args.appendSlice(allocator, td.arguments_delta);
        }
        try std.testing.expectEqual(@as(usize, 2), names.items.len);
        try std.testing.expectEqualStrings("{\"model_3d\":true}{\"model_3d\":true}", args.items);
    }
    // 7. Official Qwen4 render_tools wording
    {
        var out = std.ArrayList(u8).empty;
        defer out.deinit(allocator);
        try appendToolsDeclaration(allocator, &out, .qwen4, parsed_tools.value, null);
        try std.testing.expect(std.mem.indexOf(u8, out.items, "You may call one or more functions to assist with the user query.") != null);
        try std.testing.expect(std.mem.indexOf(u8, out.items, "If you choose to call a function, use exactly this format:") != null);
        try std.testing.expect(std.mem.indexOf(u8, out.items, "{\"type\":\"function\",\"function\":") != null);
    }
    // 8. Non-Qwen4 appendTypedJsonParam (DSML/Muse ATEM) keeps Python-style literals as strings
    {
        const cases = [_][]const u8{ "True", "False", "None", "['a', 'b']", "{'k': True}" };
        for (cases) |c| {
            var out = std.ArrayList(u8).empty;
            defer out.deinit(allocator);
            try appendTypedJsonParam(allocator, &out, c, false);
            var expected = std.ArrayList(u8).empty;
            defer expected.deinit(allocator);
            try appendJsonString(allocator, &expected, c, false);
            try std.testing.expectEqualStrings(expected.items, out.items);
        }
        // Legacy Qwen XML templates (.chatml, .lfm3) must also keep Python literals as strings.
        for ([_]ChatTemplate{ .chatml, .lfm3 }) |legacy_tpl| {
            const raw_legacy = "<tool_call>\n<function=f>\n<parameter=a>\nTrue\n</parameter>\n<parameter=b>\n['x']\n</parameter>\n</function>\n</tool_call>";
            var out_legacy = try parseOutputForTemplateWithSchemas(allocator, legacy_tpl, 20, raw_legacy, &.{});
            defer out_legacy.deinit(allocator);
            try std.testing.expectEqual(@as(usize, 1), out_legacy.calls.len);
            try std.testing.expectEqualStrings("{\"a\":\"True\",\"b\":\"['x']\"}", out_legacy.calls[0].arguments);
        }
    }
}
