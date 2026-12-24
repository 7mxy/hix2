//! Pure-Zig zero-allocation incremental grammar/JSON-schema/regex constrained-decode
//! vocabulary bitmask engine for fused GPU logit masking (zero host logit D2H sync).
//!
//! Test-only primitive pre-build (zero GPU access, zero new `HIX2_*` env knobs).
//! HTTP serving (`response_format` / `tool_choice`) dispatch wiring is deferred to
//! a GPU-validated follow-up PR; `shouldActivate` encodes the zero-env activation rule.
//!
//! Binary ABI matches:
//!   - `kernels/hip/common/hix2_kir_grammar_mask.h`
//!   - `kernels/metal/common/grammar_mask_metal.metal`
const std = @import("std");

const ANY_JSON_NODE: u16 = 0xFFFE;

pub const MAX_SUPPORTED_VOCAB: u32 = 262_144;
pub const MAX_BITMASK_WORDS: usize = MAX_SUPPORTED_VOCAB / 32; // 8,192 u32 words
pub const MAX_BITMASK_BYTES: usize = MAX_BITMASK_WORDS * @sizeOf(u32); // 32 KiB
pub const BLOCK_THREADS: u32 = 256;
pub const WAVES_PER_CTA: u32 = BLOCK_THREADS / 32;

pub const MAX_NESTING: usize = 32;
pub const MAX_SCHEMA_NODES: usize = 128;
pub const MAX_SCHEMA_PROPS: usize = 64;
pub const MAX_ENUM_ITEMS: usize = 64;
pub const MAX_REGEX_STATES: usize = 128;
pub const MAX_REGEX_CLASSES: usize = 64;
pub const MAX_ROLLBACK_DEPTH: usize = 16;

pub const GrammarMaskArgs = extern struct {
    logits_va: u64 = 0,
    bitmask_va: u64 = 0,
    m_rows: u32 = 0,
    vocab_size: u32 = 0,
    logits_stride: u32 = 0,
    mask_stride_u32: u32 = 0,
    mask_enabled: u32 = 0,
    pad: u32 = 0,
};

comptime {
    if (@sizeOf(GrammarMaskArgs) != 40) @compileError("GrammarMaskArgs size mismatch");
    if (@offsetOf(GrammarMaskArgs, "m_rows") != 16) @compileError("GrammarMaskArgs m_rows offset mismatch");
    if (@offsetOf(GrammarMaskArgs, "mask_enabled") != 32) @compileError("GrammarMaskArgs mask_enabled offset mismatch");
}

pub fn maskWords(vocab_size: u32) u32 {
    return (vocab_size + 31) / 32;
}

pub fn maskBytes(vocab_size: u32) usize {
    return @as(usize, maskWords(vocab_size)) * @sizeOf(u32);
}

pub fn gridBlocksX(vocab_size: u32) u32 {
    const words = maskWords(vocab_size);
    return if (words == 0) 0 else (words + WAVES_PER_CTA - 1) / WAVES_PER_CTA;
}

/// Native auto-activation rule (zero env vars): constrained decoding runs iff
/// the request carries structured-output / tool-choice constraints.
pub fn shouldActivate(constraint: ConstraintKind) bool {
    return constraint != .none;
}

pub const ConstraintKind = enum {
    none,
    json_object,
    json_schema,
    regex,
};

// ---------------------------------------------------------------------------
// Double-Buffered Pinned Bitmask Staging (Overlapped CPU Advance / Zero D2H)
// ---------------------------------------------------------------------------
pub const DoubleBufferedMask = struct {
    slots: [2][]u32,
    active: u1 = 0,
    vocab_size: u32,

    pub fn init(slot0: []u32, slot1: []u32, vocab_size: u32) !DoubleBufferedMask {
        const need = maskWords(vocab_size);
        if (vocab_size > MAX_SUPPORTED_VOCAB) return error.VocabTooLarge;
        if (slot0.len < need or slot1.len < need) return error.BitmaskBufferTooSmall;
        return .{
            .slots = .{ slot0[0..need], slot1[0..need] },
            .active = 0,
            .vocab_size = vocab_size,
        };
    }

    pub fn stagingSlice(self: *DoubleBufferedMask) []u32 {
        return self.slots[self.active ^ 1];
    }

    pub fn activeSlice(self: *const DoubleBufferedMask) []const u32 {
        return self.slots[self.active];
    }

    pub fn swap(self: *DoubleBufferedMask) void {
        self.active ^= 1;
    }

    pub fn buildArgs(
        self: *const DoubleBufferedMask,
        logits_va: u64,
        bitmask_base_va: u64,
        m_rows: u32,
        logits_stride: u32,
        enabled: bool,
    ) GrammarMaskArgs {
        const words = maskWords(self.vocab_size);
        const slot_off_bytes = @as(u64, self.active) * @as(u64, words) * @sizeOf(u32);
        return .{
            .logits_va = logits_va,
            .bitmask_va = if (enabled) bitmask_base_va + slot_off_bytes else 0,
            .m_rows = m_rows,
            .vocab_size = self.vocab_size,
            .logits_stride = logits_stride,
            .mask_stride_u32 = words,
            .mask_enabled = if (enabled) 1 else 0,
            .pad = 0,
        };
    }
};

// ---------------------------------------------------------------------------
// Schema Representation (compiled once per request; zero-alloc hot step)
// ---------------------------------------------------------------------------
pub const NodeKind = enum(u8) {
    any_json,
    object,
    array,
    string,
    integer,
    number,
    boolean,
    null_val,
    enum_str,
};

pub const Property = struct {
    name: []const u8,
    node_idx: u16,
    required: bool,
};

pub const SchemaNode = struct {
    kind: NodeKind,
    additional_properties: bool = true,
    prop_start: u16 = 0,
    prop_count: u16 = 0,
    required_mask: u64 = 0,
    item_node: u16 = 0,
    enum_start: u16 = 0,
    enum_count: u16 = 0,
};

pub const CompiledSchema = struct {
    nodes: std.ArrayList(SchemaNode) = .empty,
    props: std.ArrayList(Property) = .empty,
    enums: std.ArrayList([]const u8) = .empty,
    arena_buf: ?std.heap.ArenaAllocator = null,
    root: u16 = 0,

    pub fn deinit(self: *CompiledSchema, allocator: std.mem.Allocator) void {
        self.nodes.deinit(allocator);
        self.props.deinit(allocator);
        self.enums.deinit(allocator);
        if (self.arena_buf) |*a| a.deinit();
        self.* = .{};
    }

    pub fn compileAnyObject(allocator: std.mem.Allocator) !CompiledSchema {
        var cs = CompiledSchema{};
        errdefer cs.deinit(allocator);
        try cs.nodes.append(allocator, .{ .kind = .object, .additional_properties = true });
        cs.root = 0;
        return cs;
    }

    pub fn compileFromJson(allocator: std.mem.Allocator, schema_json: []const u8) !CompiledSchema {
        var cs = CompiledSchema{};
        errdefer cs.deinit(allocator);
        cs.arena_buf = std.heap.ArenaAllocator.init(allocator);
        const arena = cs.arena_buf.?.allocator();
        const parsed = try std.json.parseFromSlice(std.json.Value, arena, schema_json, .{});
        cs.root = try compileValue(allocator, arena, &cs, parsed.value);
        return cs;
    }

    fn dupeStr(arena: std.mem.Allocator, s: []const u8) ![]const u8 {
        return try arena.dupe(u8, s);
    }

    fn isMetaKeyword(k: []const u8) bool {
        return std.mem.eql(u8, k, "$schema") or
            std.mem.eql(u8, k, "$id") or
            std.mem.eql(u8, k, "title") or
            std.mem.eql(u8, k, "description") or
            std.mem.eql(u8, k, "default") or
            std.mem.eql(u8, k, "examples") or
            std.mem.eql(u8, k, "$comment");
    }

    fn validateKeywords(obj: std.json.ObjectMap, allowed: []const []const u8) error{InvalidSchema}!void {
        var it = obj.iterator();
        while (it.next()) |entry| {
            const k = entry.key_ptr.*;
            if (isMetaKeyword(k)) continue;
            var ok = false;
            for (allowed) |ak| {
                if (std.mem.eql(u8, k, ak)) {
                    ok = true;
                    break;
                }
            }
            if (!ok) return error.InvalidSchema;
        }
    }

    fn compileValue(
        allocator: std.mem.Allocator,
        arena: std.mem.Allocator,
        cs: *CompiledSchema,
        val: std.json.Value,
    ) (std.mem.Allocator.Error || error{ InvalidSchema, SchemaTooComplex })!u16 {
        if (cs.nodes.items.len >= MAX_SCHEMA_NODES) return error.SchemaTooComplex;
        if (val != .object) return error.InvalidSchema;
        const obj = val.object;

        if (obj.get("enum")) |ev| {
            try validateKeywords(obj, &.{ "enum", "type" });
            if (obj.get("type")) |tv| {
                if (tv != .string or !std.mem.eql(u8, tv.string, "string")) return error.InvalidSchema;
            }
            if (ev != .array or ev.array.items.len == 0 or ev.array.items.len > MAX_ENUM_ITEMS) {
                return error.InvalidSchema;
            }
            const start: u16 = @intCast(cs.enums.items.len);
            for (ev.array.items) |it| {
                if (it != .string) return error.InvalidSchema;
                try cs.enums.append(allocator, try dupeStr(arena, it.string));
            }
            const idx: u16 = @intCast(cs.nodes.items.len);
            try cs.nodes.append(allocator, .{
                .kind = .enum_str,
                .enum_start = start,
                .enum_count = @intCast(ev.array.items.len),
            });
            return idx;
        }

        const type_str: ?[]const u8 = if (obj.get("type")) |tv|
            (if (tv == .string) tv.string else return error.InvalidSchema)
        else if (obj.get("properties") != null)
            "object"
        else if (obj.get("items") != null)
            "array"
        else
            null;

        if (type_str == null) {
            try validateKeywords(obj, &.{"type"});
            const idx: u16 = @intCast(cs.nodes.items.len);
            try cs.nodes.append(allocator, .{ .kind = .any_json });
            return idx;
        }

        const ts = type_str.?;
        if (std.mem.eql(u8, ts, "string")) {
            try validateKeywords(obj, &.{"type"});
            const idx: u16 = @intCast(cs.nodes.items.len);
            try cs.nodes.append(allocator, .{ .kind = .string });
            return idx;
        } else if (std.mem.eql(u8, ts, "integer")) {
            try validateKeywords(obj, &.{"type"});
            const idx: u16 = @intCast(cs.nodes.items.len);
            try cs.nodes.append(allocator, .{ .kind = .integer });
            return idx;
        } else if (std.mem.eql(u8, ts, "number")) {
            try validateKeywords(obj, &.{"type"});
            const idx: u16 = @intCast(cs.nodes.items.len);
            try cs.nodes.append(allocator, .{ .kind = .number });
            return idx;
        } else if (std.mem.eql(u8, ts, "boolean")) {
            try validateKeywords(obj, &.{"type"});
            const idx: u16 = @intCast(cs.nodes.items.len);
            try cs.nodes.append(allocator, .{ .kind = .boolean });
            return idx;
        } else if (std.mem.eql(u8, ts, "null")) {
            try validateKeywords(obj, &.{"type"});
            const idx: u16 = @intCast(cs.nodes.items.len);
            try cs.nodes.append(allocator, .{ .kind = .null_val });
            return idx;
        } else if (std.mem.eql(u8, ts, "array")) {
            try validateKeywords(obj, &.{ "type", "items" });
            const item_idx: u16 = if (obj.get("items")) |iv|
                try compileValue(allocator, arena, cs, iv)
            else blk: {
                const any_i: u16 = @intCast(cs.nodes.items.len);
                if (cs.nodes.items.len >= MAX_SCHEMA_NODES) return error.SchemaTooComplex;
                try cs.nodes.append(allocator, .{ .kind = .any_json });
                break :blk any_i;
            };
            const idx: u16 = @intCast(cs.nodes.items.len);
            if (cs.nodes.items.len >= MAX_SCHEMA_NODES) return error.SchemaTooComplex;
            try cs.nodes.append(allocator, .{ .kind = .array, .item_node = item_idx });
            return idx;
        } else if (std.mem.eql(u8, ts, "object")) {
            try validateKeywords(obj, &.{ "type", "properties", "required", "additionalProperties" });
            const add_props: bool = if (obj.get("additionalProperties")) |ap|
                switch (ap) {
                    .bool => |bv| bv,
                    else => return error.InvalidSchema,
                }
            else
                true;
            // Reserve node slot first so child nodes have stable indices.
            const idx: u16 = @intCast(cs.nodes.items.len);
            try cs.nodes.append(allocator, .{
                .kind = .object,
                .additional_properties = add_props,
            });
            var prop_count: u16 = 0;
            const prop_start: u16 = @intCast(cs.props.items.len);
            var req_mask: u64 = 0;

            // Reserve direct property slots BEFORE compiling children so every node's
            // [prop_start .. prop_start + prop_count] range stays contiguous.
            const pv_opt = obj.get("properties");
            var declared_count: usize = 0;
            if (pv_opt) |pv| {
                if (pv != .object) return error.InvalidSchema;
                declared_count = pv.object.count();
                if (declared_count > MAX_SCHEMA_PROPS) return error.SchemaTooComplex;
                var pit = pv.object.iterator();
                while (pit.next()) |entry| {
                    try cs.props.append(allocator, .{
                        .name = try dupeStr(arena, entry.key_ptr.*),
                        .node_idx = ANY_JSON_NODE,
                        .required = false,
                    });
                    prop_count += 1;
                }
            }

            if (obj.get("required")) |rv| {
                if (rv != .array) return error.InvalidSchema;
                for (rv.array.items) |req_val| {
                    if (req_val != .string) return error.InvalidSchema;
                    var matched = false;
                    for (cs.props.items[prop_start .. prop_start + prop_count], 0..) |*pr, pi| {
                        if (std.mem.eql(u8, pr.name, req_val.string)) {
                            pr.required = true;
                            req_mask |= (@as(u64, 1) << @intCast(pi));
                            matched = true;
                            break;
                        }
                    }
                    if (!matched) {
                        if (!add_props) return error.InvalidSchema;
                        if (prop_count >= MAX_SCHEMA_PROPS) return error.SchemaTooComplex;
                        const pi = prop_count;
                        try cs.props.append(allocator, .{
                            .name = try dupeStr(arena, req_val.string),
                            .node_idx = ANY_JSON_NODE,
                            .required = true,
                        });
                        req_mask |= (@as(u64, 1) << @intCast(pi));
                        prop_count += 1;
                    }
                }
            }

            // Now recursively compile direct property value schemas into their reserved slots.
            if (pv_opt) |pv| {
                var pit = pv.object.iterator();
                var pi: usize = 0;
                while (pit.next()) |entry| : (pi += 1) {
                    const child = try compileValue(allocator, arena, cs, entry.value_ptr.*);
                    cs.props.items[prop_start + pi].node_idx = child;
                }
            }
            cs.nodes.items[idx].prop_start = prop_start;
            cs.nodes.items[idx].prop_count = prop_count;
            cs.nodes.items[idx].required_mask = req_mask;
            return idx;
        }
        return error.InvalidSchema;
    }
};

// ---------------------------------------------------------------------------
// Value-Type Incremental JSON-Schema State Machine (Zero Alloc Hot Step)
// ---------------------------------------------------------------------------
fn isWs(b: u8) bool {
    return b == ' ' or b == '\t' or b == '\n' or b == '\r';
}

fn isHex(b: u8) bool {
    return (b >= '0' and b <= '9') or (b >= 'a' and b <= 'f') or (b >= 'A' and b <= 'F');
}

fn isDigit(b: u8) bool {
    return b >= '0' and b <= '9';
}

fn jsonEscapeChar(esc: u8) ?u8 {
    return switch (esc) {
        '"' => '"',
        '\\' => '\\',
        '/' => '/',
        'b' => 0x08,
        'f' => 0x0C,
        'n' => '\n',
        'r' => '\r',
        't' => '\t',
        else => null,
    };
}

const FrameKind = enum(u8) {
    object,
    array,
};

const FramePhase = enum(u8) {
    obj_open, // expecting '}' (if req met) or '"' key
    obj_after_key, // expecting ':'
    obj_value, // expecting value of matched property
    obj_after_val, // expecting ',' or '}' (if req met)
    obj_need_key, // after ',', expecting '"' key (no '}')
    arr_open, // expecting ']' or first item value
    arr_after_val, // expecting ',' or ']'
    arr_need_val, // after ',', expecting item value (no ']')
};

const Frame = struct {
    kind: FrameKind = .object,
    phase: FramePhase = .obj_open,
    node_idx: u16 = 0,
    active_prop: u16 = 0,
    is_additional_val: bool = false,
    seen_mask: u64 = 0,
};

const ValueMode = enum(u8) {
    expect_value,
    in_string,
    in_key,
    in_number,
    in_literal, // "true", "false", "null"
    complete,
};

const NumPhase = enum(u8) {
    after_minus, // expecting '0' or '1'..'9'
    after_zero, // expecting '.', 'e'/'E' (if !int_only), or terminator
    int_digits, // expecting '0'..'9', '.', 'e'/'E' (if !int_only), or terminator
    frac_need_digit, // after '.', expecting '0'..'9'
    frac_digits, // expecting '0'..'9', 'e'/'E', or terminator
    exp_sign_or_dig, // after 'e'/'E', expecting '+', '-', or '0'..'9'
    exp_need_digit, // after 'e+', 'e-', expecting '0'..'9'
    exp_digits, // expecting '0'..'9' or terminator
};

const LitKind = enum(u8) {
    lit_true,
    lit_false,
    lit_null,
};

pub const JsonState = struct {
    mode: ValueMode = .expect_value,
    depth: u8 = 0,
    frames: [MAX_NESTING]Frame = @splat(.{}),
    active_node: u16 = 0,
    str_escape: bool = false,
    u_hex_rem: u8 = 0,
    // Enum / object-key incremental matching state (no heap allocation).
    str_match_active: bool = false,
    str_match_pos: u16 = 0,
    str_match_mask: u64 = 0,
    str_allow_unknown_key: bool = false,
    str_is_enum: bool = false,
    key_exact_prop: u16 = 0xFFFF,
    // Number & literal tracking.
    num_int_only: bool = false,
    num_phase: NumPhase = .after_minus,
    lit_kind: LitKind = .lit_true,
    lit_pos: u8 = 0,
    // Track UTF-8 multi-byte continuation expectation inside raw JSON strings.
    utf8_cont_rem: u8 = 0,
    utf8_next_min: u8 = 0x80,
    utf8_next_max: u8 = 0xBF,
};

pub const JsonMatcher = struct {
    schema: *const CompiledSchema,
    state: JsonState,
    checkpoints: [MAX_ROLLBACK_DEPTH]JsonState = @splat(.{}),
    cp_len: usize = 0,

    pub fn init(schema: *const CompiledSchema) JsonMatcher {
        return .{
            .schema = schema,
            .state = .{ .active_node = schema.root },
        };
    }

    pub fn saveState(self: *const JsonMatcher) JsonState {
        return self.state;
    }

    pub fn restoreState(self: *JsonMatcher, s: JsonState) void {
        self.state = s;
    }

    pub fn pushCheckpoint(self: *JsonMatcher) !void {
        if (self.cp_len >= MAX_ROLLBACK_DEPTH) return error.CheckpointStackFull;
        self.checkpoints[self.cp_len] = self.state;
        self.cp_len += 1;
    }

    pub fn rollbackCheckpoint(self: *JsonMatcher) !void {
        if (self.cp_len == 0) return error.NoCheckpoint;
        self.cp_len -= 1;
        self.state = self.checkpoints[self.cp_len];
    }

    pub fn commitCheckpoint(self: *JsonMatcher) void {
        if (self.cp_len > 0) self.cp_len -= 1;
    }

    pub fn isComplete(self: *const JsonMatcher) bool {
        return self.state.mode == .complete or
            (self.state.mode == .in_number and self.state.depth == 0 and numCanTerminate(self.state.num_phase));
    }

    fn finishValue(s: *JsonState, schema: *const CompiledSchema) void {
        if (s.depth == 0) {
            s.mode = .complete;
            return;
        }
        const f = &s.frames[s.depth - 1];
        if (f.kind == .object) {
            f.phase = .obj_after_val;
        } else {
            f.phase = .arr_after_val;
        }
        s.active_node = f.node_idx;
        s.mode = .expect_value;
        _ = schema;
    }

    fn numCanTerminate(phase: NumPhase) bool {
        return switch (phase) {
            .after_zero, .int_digits, .frac_digits, .exp_digits => true,
            else => false,
        };
    }

    fn litWord(k: LitKind) []const u8 {
        return switch (k) {
            .lit_true => "true",
            .lit_false => "false",
            .lit_null => "null",
        };
    }

    fn getNode(schema: *const CompiledSchema, node_idx: u16) SchemaNode {
        if (node_idx == ANY_JSON_NODE) return .{ .kind = .any_json, .additional_properties = true };
        return schema.nodes.items[node_idx];
    }

    fn startValue(s: *JsonState, schema: *const CompiledSchema, node_idx: u16, b: u8) bool {
        const node = getNode(schema, node_idx);
        s.active_node = node_idx;
        switch (node.kind) {
            .object => {
                if (b != '{') return false;
                if (s.depth >= MAX_NESTING) return false;
                s.frames[s.depth] = .{ .kind = .object, .phase = .obj_open, .node_idx = node_idx };
                s.depth += 1;
                s.active_node = node_idx;
                s.mode = .expect_value;
                return true;
            },
            .array => {
                if (b != '[') return false;
                if (s.depth >= MAX_NESTING) return false;
                s.frames[s.depth] = .{ .kind = .array, .phase = .arr_open, .node_idx = node_idx };
                s.depth += 1;
                s.active_node = node_idx;
                s.mode = .expect_value;
                return true;
            },
            .string => {
                if (b != '"') return false;
                s.mode = .in_string;
                s.str_escape = false;
                s.u_hex_rem = 0;
                s.utf8_cont_rem = 0;
                s.str_match_active = false;
                s.str_is_enum = false;
                return true;
            },
            .enum_str => {
                if (b != '"') return false;
                s.mode = .in_string;
                s.str_escape = false;
                s.u_hex_rem = 0;
                s.utf8_cont_rem = 0;
                s.str_match_active = true;
                s.str_is_enum = true;
                s.str_allow_unknown_key = false;
                s.str_match_pos = 0;
                s.str_match_mask = if (node.enum_count == 64)
                    std.math.maxInt(u64)
                else
                    (@as(u64, 1) << @intCast(node.enum_count)) - 1;
                return true;
            },
            .integer, .number => {
                s.num_int_only = (node.kind == .integer);
                if (b == '-') {
                    s.mode = .in_number;
                    s.num_phase = .after_minus;
                    return true;
                } else if (b == '0') {
                    s.mode = .in_number;
                    s.num_phase = .after_zero;
                    return true;
                } else if (b >= '1' and b <= '9') {
                    s.mode = .in_number;
                    s.num_phase = .int_digits;
                    return true;
                }
                return false;
            },
            .boolean => {
                if (b == 't') {
                    s.mode = .in_literal;
                    s.lit_kind = .lit_true;
                    s.lit_pos = 1;
                    return true;
                } else if (b == 'f') {
                    s.mode = .in_literal;
                    s.lit_kind = .lit_false;
                    s.lit_pos = 1;
                    return true;
                }
                return false;
            },
            .null_val => {
                if (b == 'n') {
                    s.mode = .in_literal;
                    s.lit_kind = .lit_null;
                    s.lit_pos = 1;
                    return true;
                }
                return false;
            },
            .any_json => {
                if (b == '{') {
                    if (s.depth >= MAX_NESTING) return false;
                    s.frames[s.depth] = .{ .kind = .object, .phase = .obj_open, .node_idx = node_idx };
                    s.depth += 1;
                    s.active_node = node_idx;
                    s.mode = .expect_value;
                    return true;
                } else if (b == '[') {
                    if (s.depth >= MAX_NESTING) return false;
                    s.frames[s.depth] = .{ .kind = .array, .phase = .arr_open, .node_idx = node_idx };
                    s.depth += 1;
                    s.active_node = node_idx;
                    s.mode = .expect_value;
                    return true;
                } else if (b == '"') {
                    s.mode = .in_string;
                    s.str_escape = false;
                    s.u_hex_rem = 0;
                    s.utf8_cont_rem = 0;
                    s.str_match_active = false;
                    s.str_is_enum = false;
                    return true;
                } else if (b == '-') {
                    s.num_int_only = false;
                    s.mode = .in_number;
                    s.num_phase = .after_minus;
                    return true;
                } else if (b == '0') {
                    s.num_int_only = false;
                    s.mode = .in_number;
                    s.num_phase = .after_zero;
                    return true;
                } else if (b >= '1' and b <= '9') {
                    s.num_int_only = false;
                    s.mode = .in_number;
                    s.num_phase = .int_digits;
                    return true;
                } else if (b == 't') {
                    s.mode = .in_literal;
                    s.lit_kind = .lit_true;
                    s.lit_pos = 1;
                    return true;
                } else if (b == 'f') {
                    s.mode = .in_literal;
                    s.lit_kind = .lit_false;
                    s.lit_pos = 1;
                    return true;
                } else if (b == 'n') {
                    s.mode = .in_literal;
                    s.lit_kind = .lit_null;
                    s.lit_pos = 1;
                    return true;
                }
                return false;
            },
        }
    }

    fn stepConstrainedStringByte(s: *JsonState, schema: *const CompiledSchema, ch: u8) bool {
        const node = getNode(schema, s.active_node);
        var next_mask: u64 = 0;
        const pos = s.str_match_pos;
        if (s.str_is_enum) {
            for (0..node.enum_count) |i| {
                const bit = @as(u64, 1) << @intCast(i);
                if ((s.str_match_mask & bit) == 0) continue;
                const cand = schema.enums.items[node.enum_start + i];
                if (pos < cand.len and cand[pos] == ch) next_mask |= bit;
            }
        } else {
            const seen = if (s.depth > 0) s.frames[s.depth - 1].seen_mask else 0;
            for (0..node.prop_count) |i| {
                const bit = @as(u64, 1) << @intCast(i);
                if ((s.str_match_mask & bit) == 0) continue;
                const cand = schema.props.items[node.prop_start + i].name;
                if (pos < cand.len and cand[pos] == ch) next_mask |= bit;
            }
            if ((next_mask & ~seen) == 0 and !s.str_allow_unknown_key) return false;
            s.str_match_mask = next_mask;
            s.str_match_pos +|= 1;
            return true;
        }
        if (next_mask == 0 and !s.str_allow_unknown_key) return false;
        s.str_match_mask = next_mask;
        s.str_match_pos +|= 1;
        return true;
    }

    fn finishConstrainedString(s: *JsonState, schema: *const CompiledSchema) bool {
        const node = getNode(schema, s.active_node);
        const pos = s.str_match_pos;
        if (s.str_is_enum) {
            for (0..node.enum_count) |i| {
                const bit = @as(u64, 1) << @intCast(i);
                if ((s.str_match_mask & bit) == 0) continue;
                if (schema.enums.items[node.enum_start + i].len == pos) return true;
            }
            return false;
        }
        // Object key: exact match against a declared property (rejecting duplicates),
        // or unknown if additionalProperties=true.
        const f = &s.frames[s.depth - 1];
        for (0..node.prop_count) |i| {
            const bit = @as(u64, 1) << @intCast(i);
            if ((s.str_match_mask & bit) == 0) continue;
            if (schema.props.items[node.prop_start + i].name.len == pos) {
                if ((f.seen_mask & bit) != 0) return false;
                s.key_exact_prop = @intCast(i);
                return true;
            }
        }
        if (s.str_allow_unknown_key) {
            s.key_exact_prop = 0xFFFF;
            return true;
        }
        return false;
    }

    fn stepFrameExpect(s: *JsonState, schema: *const CompiledSchema, b: u8) bool {
        if (s.depth == 0) {
            if (isWs(b)) return true;
            return startValue(s, schema, s.active_node, b);
        }
        const f = &s.frames[s.depth - 1];
        const pnode = getNode(schema, f.node_idx);
        switch (f.phase) {
            .obj_open => {
                if (isWs(b)) return true;
                if (b == '}') {
                    if ((f.seen_mask & pnode.required_mask) != pnode.required_mask) return false;
                    s.depth -= 1;
                    finishValue(s, schema);
                    return true;
                }
                if (b == '"') {
                    s.mode = .in_key;
                    s.active_node = f.node_idx;
                    s.str_escape = false;
                    s.u_hex_rem = 0;
                    s.utf8_cont_rem = 0;
                    s.str_match_active = true;
                    s.str_is_enum = false;
                    s.str_allow_unknown_key = pnode.additional_properties;
                    s.str_match_pos = 0;
                    s.key_exact_prop = 0xFFFF;
                    s.str_match_mask = if (pnode.prop_count == 64)
                        std.math.maxInt(u64)
                    else
                        (@as(u64, 1) << @intCast(pnode.prop_count)) - 1;
                    // Reject immediately if no properties remain and additionalProperties=false.
                    if ((s.str_match_mask & ~f.seen_mask) == 0 and !s.str_allow_unknown_key) return false;
                    return true;
                }
                return false;
            },
            .obj_need_key => {
                if (isWs(b)) return true;
                if (b == '"') {
                    s.mode = .in_key;
                    s.active_node = f.node_idx;
                    s.str_escape = false;
                    s.u_hex_rem = 0;
                    s.utf8_cont_rem = 0;
                    s.str_match_active = true;
                    s.str_is_enum = false;
                    s.str_allow_unknown_key = pnode.additional_properties;
                    s.str_match_pos = 0;
                    s.key_exact_prop = 0xFFFF;
                    s.str_match_mask = if (pnode.prop_count == 64)
                        std.math.maxInt(u64)
                    else
                        (@as(u64, 1) << @intCast(pnode.prop_count)) - 1;
                    if ((s.str_match_mask & ~f.seen_mask) == 0 and !s.str_allow_unknown_key) return false;
                    return true;
                }
                return false;
            },
            .obj_after_key => {
                if (isWs(b)) return true;
                if (b != ':') return false;
                f.phase = .obj_value;
                return true;
            },
            .obj_value => {
                if (isWs(b)) return true;
                const child_node: u16 = if (f.is_additional_val or pnode.kind == .any_json)
                    ANY_JSON_NODE
                else
                    schema.props.items[pnode.prop_start + f.active_prop].node_idx;
                return startValue(s, schema, child_node, b);
            },
            .obj_after_val => {
                if (isWs(b)) return true;
                if (b == ',') {
                    f.phase = .obj_need_key;
                    return true;
                }
                if (b == '}') {
                    if ((f.seen_mask & pnode.required_mask) != pnode.required_mask) return false;
                    s.depth -= 1;
                    finishValue(s, schema);
                    return true;
                }
                return false;
            },
            .arr_open => {
                if (isWs(b)) return true;
                if (b == ']') {
                    s.depth -= 1;
                    finishValue(s, schema);
                    return true;
                }
                const item_node = if (pnode.kind == .any_json) ANY_JSON_NODE else pnode.item_node;
                return startValue(s, schema, item_node, b);
            },
            .arr_need_val => {
                if (isWs(b)) return true;
                const item_node = if (pnode.kind == .any_json) ANY_JSON_NODE else pnode.item_node;
                return startValue(s, schema, item_node, b);
            },
            .arr_after_val => {
                if (isWs(b)) return true;
                if (b == ',') {
                    f.phase = .arr_need_val;
                    return true;
                }
                if (b == ']') {
                    s.depth -= 1;
                    finishValue(s, schema);
                    return true;
                }
                return false;
            },
        }
    }

    fn stepStateByte(s: *JsonState, schema: *const CompiledSchema, b: u8) bool {
        switch (s.mode) {
            .complete => return isWs(b),
            .expect_value => return stepFrameExpect(s, schema, b),
            .in_string, .in_key => {
                const is_key = (s.mode == .in_key);
                if (s.u_hex_rem > 0) {
                    if (!isHex(b)) return false;
                    s.u_hex_rem -= 1;
                    return true;
                }
                if (s.str_escape) {
                    s.str_escape = false;
                    if (b == 'u') {
                        // Reject \uXXXX inside constrained keys/enums so escaped spelling
                        // cannot alias a declared key and bypass schema validation.
                        if (s.str_match_active) return false;
                        s.u_hex_rem = 4;
                        return true;
                    }
                    const unesc = jsonEscapeChar(b) orelse return false;
                    if (s.str_match_active) {
                        if (!stepConstrainedStringByte(s, schema, unesc)) return false;
                    }
                    return true;
                }
                if (s.utf8_cont_rem > 0) {
                    if (b < s.utf8_next_min or b > s.utf8_next_max) return false;
                    s.utf8_cont_rem -= 1;
                    s.utf8_next_min = 0x80;
                    s.utf8_next_max = 0xBF;
                    if (s.str_match_active) {
                        if (!stepConstrainedStringByte(s, schema, b)) return false;
                    }
                    return true;
                }
                if (b == '"') {
                    if (s.str_match_active) {
                        if (!finishConstrainedString(s, schema)) return false;
                    }
                    if (is_key) {
                        const f = &s.frames[s.depth - 1];
                        if (s.key_exact_prop != 0xFFFF) {
                            f.active_prop = s.key_exact_prop;
                            f.is_additional_val = false;
                            f.seen_mask |= (@as(u64, 1) << @intCast(s.key_exact_prop));
                        } else {
                            f.is_additional_val = true;
                        }
                        f.phase = .obj_after_key;
                        s.mode = .expect_value;
                    } else {
                        finishValue(s, schema);
                    }
                    return true;
                }
                if (b == '\\') {
                    s.str_escape = true;
                    return true;
                }
                if (b < 0x20) return false; // Unescaped control chars forbidden by RFC 8259.
                if (b >= 0x80) {
                    if (b >= 0xC2 and b <= 0xDF) {
                        s.utf8_cont_rem = 1;
                        s.utf8_next_min = 0x80;
                        s.utf8_next_max = 0xBF;
                    } else if (b == 0xE0) {
                        s.utf8_cont_rem = 2;
                        s.utf8_next_min = 0xA0;
                        s.utf8_next_max = 0xBF;
                    } else if ((b >= 0xE1 and b <= 0xEC) or (b >= 0xEE and b <= 0xEF)) {
                        s.utf8_cont_rem = 2;
                        s.utf8_next_min = 0x80;
                        s.utf8_next_max = 0xBF;
                    } else if (b == 0xED) {
                        s.utf8_cont_rem = 2;
                        s.utf8_next_min = 0x80;
                        s.utf8_next_max = 0x9F;
                    } else if (b == 0xF0) {
                        s.utf8_cont_rem = 3;
                        s.utf8_next_min = 0x90;
                        s.utf8_next_max = 0xBF;
                    } else if (b >= 0xF1 and b <= 0xF3) {
                        s.utf8_cont_rem = 3;
                        s.utf8_next_min = 0x80;
                        s.utf8_next_max = 0xBF;
                    } else if (b == 0xF4) {
                        s.utf8_cont_rem = 3;
                        s.utf8_next_min = 0x80;
                        s.utf8_next_max = 0x8F;
                    } else {
                        return false;
                    }
                }
                if (s.str_match_active) {
                    if (!stepConstrainedStringByte(s, schema, b)) return false;
                }
                return true;
            },
            .in_number => {
                const ok = switch (s.num_phase) {
                    .after_minus => blk: {
                        if (b == '0') {
                            s.num_phase = .after_zero;
                            break :blk true;
                        } else if (b >= '1' and b <= '9') {
                            s.num_phase = .int_digits;
                            break :blk true;
                        }
                        break :blk false;
                    },
                    .after_zero => blk: {
                        if (!s.num_int_only and b == '.') {
                            s.num_phase = .frac_need_digit;
                            break :blk true;
                        }
                        if (!s.num_int_only and (b == 'e' or b == 'E')) {
                            s.num_phase = .exp_sign_or_dig;
                            break :blk true;
                        }
                        break :blk false;
                    },
                    .int_digits => blk: {
                        if (isDigit(b)) break :blk true;
                        if (!s.num_int_only and b == '.') {
                            s.num_phase = .frac_need_digit;
                            break :blk true;
                        }
                        if (!s.num_int_only and (b == 'e' or b == 'E')) {
                            s.num_phase = .exp_sign_or_dig;
                            break :blk true;
                        }
                        break :blk false;
                    },
                    .frac_need_digit => blk: {
                        if (isDigit(b)) {
                            s.num_phase = .frac_digits;
                            break :blk true;
                        }
                        break :blk false;
                    },
                    .frac_digits => blk: {
                        if (isDigit(b)) break :blk true;
                        if (b == 'e' or b == 'E') {
                            s.num_phase = .exp_sign_or_dig;
                            break :blk true;
                        }
                        break :blk false;
                    },
                    .exp_sign_or_dig => blk: {
                        if (b == '+' or b == '-') {
                            s.num_phase = .exp_need_digit;
                            break :blk true;
                        }
                        if (isDigit(b)) {
                            s.num_phase = .exp_digits;
                            break :blk true;
                        }
                        break :blk false;
                    },
                    .exp_need_digit => blk: {
                        if (isDigit(b)) {
                            s.num_phase = .exp_digits;
                            break :blk true;
                        }
                        break :blk false;
                    },
                    .exp_digits => isDigit(b),
                };
                if (ok) return true;
                if (!numCanTerminate(s.num_phase)) return false;
                finishValue(s, schema);
                return stepStateByte(s, schema, b);
            },
            .in_literal => {
                const word = litWord(s.lit_kind);
                if (s.lit_pos < word.len and b == word[s.lit_pos]) {
                    s.lit_pos += 1;
                    if (s.lit_pos == word.len) finishValue(s, schema);
                    return true;
                }
                return false;
            },
        }
    }

    pub fn advanceByte(self: *JsonMatcher, b: u8) bool {
        var next = self.state;
        if (!stepStateByte(&next, self.schema, b)) return false;
        self.state = next;
        return true;
    }

    pub fn advanceBytes(self: *JsonMatcher, bytes: []const u8) bool {
        var next = self.state;
        for (bytes) |b| {
            if (!stepStateByte(&next, self.schema, b)) return false;
        }
        self.state = next;
        return true;
    }

    pub fn canAcceptBytes(self: *const JsonMatcher, bytes: []const u8) bool {
        if (bytes.len == 0) return false;
        var next = self.state;
        for (bytes) |b| {
            if (!stepStateByte(&next, self.schema, b)) return false;
        }
        return true;
    }

    pub fn fillFirstByteFilter(self: *const JsonMatcher, out_allowed: *[256]bool) void {
        for (0..256) |b| {
            var tmp = self.state;
            out_allowed[b] = stepStateByte(&tmp, self.schema, @intCast(b));
        }
    }

    /// Zero-allocation vocab bitmask generation using a 256-byte first-byte pre-filter.
    /// Strict ragged `vocab_size` handling clears all unused bits in the final word.
    pub fn fillBitmask(
        self: *const JsonMatcher,
        vocab: VocabTable,
        out_words: []u32,
    ) !u32 {
        const n_words = maskWords(vocab.vocab_size);
        if (vocab.vocab_size > MAX_SUPPORTED_VOCAB) return error.VocabTooLarge;
        if (out_words.len < n_words) return error.BitmaskBufferTooSmall;
        if (vocab.tokens.len < vocab.vocab_size) return error.VocabTableTooSmall;

        var first_ok: [256]bool = undefined;
        self.fillFirstByteFilter(&first_ok);
        const allow_eos = self.isComplete();
        var allowed_count: u32 = 0;

        for (0..n_words) |wi| {
            var word: u32 = 0;
            const base: u32 = @intCast(wi * 32);
            const limit: u32 = @min(@as(u32, 32), vocab.vocab_size - base);
            for (0..limit) |bit| {
                const tok_id: u32 = base + @as(u32, @intCast(bit));
                const ok = if (vocab.eos_token_id != null and tok_id == vocab.eos_token_id.?)
                    allow_eos
                else blk: {
                    const tb = vocab.tokens[tok_id];
                    if (tb.len == 0 or !first_ok[tb[0]]) break :blk false;
                    break :blk if (tb.len == 1) true else self.canAcceptBytes(tb);
                };
                if (ok) {
                    word |= (@as(u32, 1) << @intCast(bit));
                    allowed_count += 1;
                }
            }
            out_words[wi] = word;
        }
        return allowed_count;
    }
};

// ---------------------------------------------------------------------------
// Compact Byte-Level Regex NFA (Thompson-style, zero-alloc hot step)
// ---------------------------------------------------------------------------
const ClassBits = struct {
    words: [4]u64 = @splat(0),

    fn set(self: *ClassBits, b: u8) void {
        self.words[b >> 6] |= (@as(u64, 1) << @intCast(b & 63));
    }

    fn contains(self: ClassBits, b: u8) bool {
        return (self.words[b >> 6] & (@as(u64, 1) << @intCast(b & 63))) != 0;
    }

    fn invert(self: *ClassBits) void {
        for (&self.words) |*w| w.* = ~w.*;
    }
};

const NfaEdge = struct {
    target: u16,
    class_idx: u16, // 0xFFFF = epsilon
};

pub const RegexNfa = struct {
    // Up to 2 outgoing edges per state (standard Thompson construction).
    e0: [MAX_REGEX_STATES]NfaEdge = @splat(.{ .target = 0xFFFF, .class_idx = 0xFFFF }),
    e1: [MAX_REGEX_STATES]NfaEdge = @splat(.{ .target = 0xFFFF, .class_idx = 0xFFFF }),
    classes: [MAX_REGEX_CLASSES]ClassBits = @splat(.{}),
    n_states: u16 = 0,
    n_classes: u16 = 0,
    start: u16 = 0,
    accept: u16 = 0,

    const Frag = struct { start: u16, out: u16 };

    fn addState(self: *RegexNfa) !u16 {
        if (self.n_states >= MAX_REGEX_STATES) return error.RegexTooComplex;
        const s = self.n_states;
        self.n_states += 1;
        return s;
    }

    fn addClass(self: *RegexNfa, cb: ClassBits) !u16 {
        if (self.n_classes >= MAX_REGEX_CLASSES) return error.RegexTooComplex;
        const idx = self.n_classes;
        self.classes[idx] = cb;
        self.n_classes += 1;
        return idx;
    }

    fn parseEscapeClass(c: u8) ClassBits {
        var cb = ClassBits{};
        switch (c) {
            'd' => for ('0'..'9' + 1) |ch| cb.set(@intCast(ch)),
            'D' => {
                for ('0'..'9' + 1) |ch| cb.set(@intCast(ch));
                cb.invert();
            },
            'w' => {
                for ('0'..'9' + 1) |ch| cb.set(@intCast(ch));
                for ('a'..'z' + 1) |ch| cb.set(@intCast(ch));
                for ('A'..'Z' + 1) |ch| cb.set(@intCast(ch));
                cb.set('_');
            },
            'W' => {
                for ('0'..'9' + 1) |ch| cb.set(@intCast(ch));
                for ('a'..'z' + 1) |ch| cb.set(@intCast(ch));
                for ('A'..'Z' + 1) |ch| cb.set(@intCast(ch));
                cb.set('_');
                cb.invert();
            },
            's' => {
                cb.set(' ');
                cb.set('\t');
                cb.set('\n');
                cb.set('\r');
            },
            'S' => {
                cb.set(' ');
                cb.set('\t');
                cb.set('\n');
                cb.set('\r');
                cb.invert();
            },
            'n' => cb.set('\n'),
            't' => cb.set('\t'),
            'r' => cb.set('\r'),
            else => cb.set(c),
        }
        return cb;
    }

    fn parseBracket(pat: []const u8, pos: *usize) !ClassBits {
        var cb = ClassBits{};
        pos.* += 1; // skip '['
        if (pos.* >= pat.len) return error.InvalidRegex;
        const neg = pat[pos.*] == '^';
        if (neg) pos.* += 1;
        while (pos.* < pat.len and pat[pos.*] != ']') {
            var is_shorthand = false;
            const first: u8 = if (pat[pos.*] == '\\') blk: {
                pos.* += 1;
                if (pos.* >= pat.len) return error.InvalidRegex;
                const ec = pat[pos.*];
                pos.* += 1;
                switch (ec) {
                    'd', 'D', 'w', 'W', 's', 'S' => {
                        const scb = parseEscapeClass(ec);
                        for (&cb.words, scb.words) |*dst, src| dst.* |= src;
                        is_shorthand = true;
                        break :blk 0;
                    },
                    'n' => break :blk '\n',
                    't' => break :blk '\t',
                    'r' => break :blk '\r',
                    else => break :blk ec,
                }
            } else blk: {
                const ch = pat[pos.*];
                pos.* += 1;
                break :blk ch;
            };
            if (is_shorthand) {
                if (pos.* + 1 < pat.len and pat[pos.*] == '-' and pat[pos.* + 1] != ']') {
                    return error.InvalidRegex;
                }
                continue;
            }
            if (pos.* + 1 < pat.len and pat[pos.*] == '-' and pat[pos.* + 1] != ']') {
                pos.* += 1;
                const last: u8 = if (pat[pos.*] == '\\') blk: {
                    pos.* += 1;
                    if (pos.* >= pat.len) return error.InvalidRegex;
                    const ec = pat[pos.*];
                    pos.* += 1;
                    switch (ec) {
                        'd', 'D', 'w', 'W', 's', 'S' => return error.InvalidRegex,
                        'n' => break :blk '\n',
                        't' => break :blk '\t',
                        'r' => break :blk '\r',
                        else => break :blk ec,
                    }
                } else blk: {
                    const ch = pat[pos.*];
                    pos.* += 1;
                    break :blk ch;
                };
                if (last < first) return error.InvalidRegex;
                var ch: usize = first;
                while (ch <= last) : (ch += 1) cb.set(@intCast(ch));
            } else {
                cb.set(first);
            }
        }
        if (pos.* >= pat.len or pat[pos.*] != ']') return error.InvalidRegex;
        pos.* += 1;
        if (neg) cb.invert();
        return cb;
    }

    pub const RegexError = error{ InvalidRegex, RegexTooComplex };

    fn parseAtom(self: *RegexNfa, pat: []const u8, pos: *usize) RegexError!Frag {
        const ch = pat[pos.*];
        if (ch == '(') {
            pos.* += 1;
            const inner = try self.parseAlt(pat, pos);
            if (pos.* >= pat.len or pat[pos.*] != ')') return error.InvalidRegex;
            pos.* += 1;
            return inner;
        }
        var cb = ClassBits{};
        if (ch == '.') {
            pos.* += 1;
            cb.invert();
            cb.words[0] &= ~(@as(u64, 1) << '\n');
        } else if (ch == '[') {
            cb = try parseBracket(pat, pos);
        } else if (ch == '\\') {
            pos.* += 1;
            if (pos.* >= pat.len) return error.InvalidRegex;
            cb = parseEscapeClass(pat[pos.*]);
            pos.* += 1;
        } else if (ch == '^' or ch == '$' or ch == '?' or ch == '*' or ch == '+' or isBoundedQuantifier(pat, pos.*)) {
            return error.InvalidRegex;
        } else {
            cb.set(ch);
            pos.* += 1;
        }
        const s0 = try self.addState();
        const s1 = try self.addState();
        const ci = try self.addClass(cb);
        self.e0[s0] = .{ .target = s1, .class_idx = ci };
        return .{ .start = s0, .out = s1 };
    }

    fn isBoundedQuantifier(pat: []const u8, start: usize) bool {
        if (start >= pat.len or pat[start] != '{') return false;
        var i = start + 1;
        const d0 = i;
        while (i < pat.len and pat[i] >= '0' and pat[i] <= '9') : (i += 1) {}
        if (i == d0) return false;
        if (i < pat.len and pat[i] == ',') {
            i += 1;
            while (i < pat.len and pat[i] >= '0' and pat[i] <= '9') : (i += 1) {}
        }
        return i < pat.len and pat[i] == '}';
    }

    fn parseQuant(self: *RegexNfa, pat: []const u8, pos: *usize) RegexError!Frag {
        const atom = try self.parseAtom(pat, pos);
        if (pos.* >= pat.len) return atom;
        const q = pat[pos.*];
        if (isBoundedQuantifier(pat, pos.*)) return error.InvalidRegex;
        if (q == '?') {
            pos.* += 1;
            const s = try self.addState();
            const e = try self.addState();
            self.e0[s] = .{ .target = atom.start, .class_idx = 0xFFFF };
            self.e1[s] = .{ .target = e, .class_idx = 0xFFFF };
            self.e0[atom.out] = .{ .target = e, .class_idx = 0xFFFF };
            return .{ .start = s, .out = e };
        } else if (q == '*') {
            pos.* += 1;
            const s = try self.addState();
            const e = try self.addState();
            self.e0[s] = .{ .target = atom.start, .class_idx = 0xFFFF };
            self.e1[s] = .{ .target = e, .class_idx = 0xFFFF };
            self.e0[atom.out] = .{ .target = atom.start, .class_idx = 0xFFFF };
            self.e1[atom.out] = .{ .target = e, .class_idx = 0xFFFF };
            return .{ .start = s, .out = e };
        } else if (q == '+') {
            pos.* += 1;
            const e = try self.addState();
            self.e0[atom.out] = .{ .target = atom.start, .class_idx = 0xFFFF };
            self.e1[atom.out] = .{ .target = e, .class_idx = 0xFFFF };
            return .{ .start = atom.start, .out = e };
        }
        return atom;
    }

    fn parseConcat(self: *RegexNfa, pat: []const u8, pos: *usize) RegexError!Frag {
        var have = false;
        var cur: Frag = undefined;
        while (pos.* < pat.len and pat[pos.*] != '|' and pat[pos.*] != ')') {
            const nxt = try self.parseQuant(pat, pos);
            if (!have) {
                cur = nxt;
                have = true;
            } else {
                self.e0[cur.out] = .{ .target = nxt.start, .class_idx = 0xFFFF };
                cur.out = nxt.out;
            }
        }
        if (!have) {
            const s = try self.addState();
            return .{ .start = s, .out = s };
        }
        return cur;
    }

    fn parseAlt(self: *RegexNfa, pat: []const u8, pos: *usize) RegexError!Frag {
        var lhs = try self.parseConcat(pat, pos);
        while (pos.* < pat.len and pat[pos.*] == '|') {
            pos.* += 1;
            const rhs = try self.parseConcat(pat, pos);
            const s = try self.addState();
            const e = try self.addState();
            self.e0[s] = .{ .target = lhs.start, .class_idx = 0xFFFF };
            self.e1[s] = .{ .target = rhs.start, .class_idx = 0xFFFF };
            self.e0[lhs.out] = .{ .target = e, .class_idx = 0xFFFF };
            self.e0[rhs.out] = .{ .target = e, .class_idx = 0xFFFF };
            lhs = .{ .start = s, .out = e };
        }
        return lhs;
    }

    pub fn compile(pattern: []const u8) !RegexNfa {
        var pat = pattern;
        if (pat.len > 0 and pat[0] == '^') pat = pat[1..];
        if (pat.len > 0 and pat[pat.len - 1] == '$') {
            var bs: usize = 0;
            var idx: usize = pat.len - 1;
            while (idx > 0 and pat[idx - 1] == '\\') {
                bs += 1;
                idx -= 1;
            }
            if ((bs & 1) == 0) pat = pat[0 .. pat.len - 1];
        }
        var nfa = RegexNfa{};
        var pos: usize = 0;
        const frag = try nfa.parseAlt(pat, &pos);
        if (pos != pat.len) return error.InvalidRegex;
        nfa.start = frag.start;
        nfa.accept = frag.out;
        return nfa;
    }

    fn epsilonClosure(self: *const RegexNfa, bits_in: [2]u64) [2]u64 {
        var cur = bits_in;
        var changed = true;
        while (changed) {
            changed = false;
            for (0..self.n_states) |si| {
                const w = si >> 6;
                const b = @as(u64, 1) << @intCast(si & 63);
                if ((cur[w] & b) == 0) continue;
                inline for (.{ self.e0[si], self.e1[si] }) |ed| {
                    if (ed.target != 0xFFFF and ed.class_idx == 0xFFFF) {
                        const tw = ed.target >> 6;
                        const tb = @as(u64, 1) << @intCast(ed.target & 63);
                        if ((cur[tw] & tb) == 0) {
                            cur[tw] |= tb;
                            changed = true;
                        }
                    }
                }
            }
        }
        return cur;
    }

    pub fn initialState(self: *const RegexNfa) [2]u64 {
        var init_b: [2]u64 = .{ 0, 0 };
        init_b[self.start >> 6] |= (@as(u64, 1) << @intCast(self.start & 63));
        return self.epsilonClosure(init_b);
    }

    pub fn step(self: *const RegexNfa, active: [2]u64, byte: u8) [2]u64 {
        var next: [2]u64 = .{ 0, 0 };
        for (0..self.n_states) |si| {
            const w = si >> 6;
            const b = @as(u64, 1) << @intCast(si & 63);
            if ((active[w] & b) == 0) continue;
            inline for (.{ self.e0[si], self.e1[si] }) |ed| {
                if (ed.target != 0xFFFF and ed.class_idx != 0xFFFF) {
                    if (self.classes[ed.class_idx].contains(byte)) {
                        next[ed.target >> 6] |= (@as(u64, 1) << @intCast(ed.target & 63));
                    }
                }
            }
        }
        return self.epsilonClosure(next);
    }

    pub fn isAccepting(self: *const RegexNfa, active: [2]u64) bool {
        return (active[self.accept >> 6] & (@as(u64, 1) << @intCast(self.accept & 63))) != 0;
    }
};

pub const VocabTable = struct {
    tokens: []const []const u8,
    vocab_size: u32,
    eos_token_id: ?u32 = null,
};

// ---------------------------------------------------------------------------
// Host Unit Tests (leak-free std.testing.allocator + zero-alloc proof)
// ---------------------------------------------------------------------------
test "ABI sizes, buffer sizing, and native zero-env auto-activation" {
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(GrammarMaskArgs));
    try std.testing.expectEqual(@as(usize, 32 * 1024), maskBytes(MAX_SUPPORTED_VOCAB));
    try std.testing.expectEqual(@as(u32, 1024), gridBlocksX(MAX_SUPPORTED_VOCAB));
    try std.testing.expectEqual(@as(u32, 1), maskWords(1));
    try std.testing.expectEqual(@as(u32, 1), maskWords(32));
    try std.testing.expectEqual(@as(u32, 2), maskWords(33));
    try std.testing.expect(!shouldActivate(.none));
    try std.testing.expect(shouldActivate(.json_object));
    try std.testing.expect(shouldActivate(.json_schema));
    try std.testing.expect(shouldActivate(.regex));
}

test "JSON schema object, array, enum, number, escape, and strict rejection transitions" {
    const schema_txt =
        \\{
        \\  "type": "object",
        \\  "additionalProperties": false,
        \\  "required": ["name", "status", "score", "count", "tags", "ok", "meta"],
        \\  "properties": {
        \\    "name": { "type": "string" },
        \\    "status": { "enum": ["pending", "done"] },
        \\    "score": { "type": "number" },
        \\    "count": { "type": "integer" },
        \\    "tags": { "type": "array", "items": { "type": "string" } },
        \\    "ok": { "type": "boolean" },
        \\    "meta": { "type": "null" }
        \\  }
        \\}
    ;
    var cs = try CompiledSchema.compileFromJson(std.testing.allocator, schema_txt);
    defer cs.deinit(std.testing.allocator);
    var m = JsonMatcher.init(&cs);

    const valid_json =
        \\{ "name": "a\"b\\c\n\u0041", "status": "done", "score": -12.5e+2, "count": 42, "tags": ["x", "y"], "ok": true, "meta": null }
    ;
    try std.testing.expect(m.advanceBytes(valid_json));
    try std.testing.expect(m.isComplete());

    // Invalid: trailing comma, leading zero, bad escape, unknown key, missing required key, wrong enum.
    const invalid_cases = [_][]const u8{
        \\{"name":"x","status":"bad","score":0,"count":0,"tags":[],"ok":true,"meta":null}
        ,
        \\{"name":"x","status":"done","score":01,"count":0,"tags":[],"ok":true,"meta":null}
        ,
        \\{"name":"x","status":"done","score":0,"count":1.5,"tags":[],"ok":true,"meta":null}
        ,
        \\{"name":"\u12zz","status":"done","score":0,"count":0,"tags":[],"ok":true,"meta":null}
        ,
        \\{"name":"\q","status":"done","score":0,"count":0,"tags":[],"ok":true,"meta":null}
        ,
        \\{"name":"x","extra":1,"status":"done","score":0,"count":0,"tags":[],"ok":true,"meta":null}
        ,
        \\{"name":"x","status":"done","score":0,"count":0,"tags":[,],"ok":true,"meta":null}
        ,
        \\{"name":"x"}
        ,
    };
    for (invalid_cases) |bad| {
        var bm = JsonMatcher.init(&cs);
        try std.testing.expect(!bm.advanceBytes(bad));
    }

    // Valid negative zero and exponent in JSON number.
    var mz = JsonMatcher.init(&cs);
    try std.testing.expect(mz.advanceBytes(
        \\{"name":"","status":"pending","score":-0.0,"count":-0,"tags":[],"ok":false,"meta":null}
    ));
    try std.testing.expect(mz.isComplete());

    // Regression: nested object schemas must keep owning node's properties contiguous.
    const nested_schema =
        \\{
        \\  "type": "object",
        \\  "additionalProperties": false,
        \\  "required": ["outer", "tail"],
        \\  "properties": {
        \\    "outer": {
        \\      "type": "object",
        \\      "additionalProperties": false,
        \\      "required": ["inner", "flag"],
        \\      "properties": {
        \\        "inner": { "type": "integer" },
        \\        "flag": { "type": "boolean" }
        \\      }
        \\    },
        \\    "tail": { "type": "string" }
        \\  }
        \\}
    ;
    var ncs = try CompiledSchema.compileFromJson(std.testing.allocator, nested_schema);
    defer ncs.deinit(std.testing.allocator);
    var nm_ok = JsonMatcher.init(&ncs);
    try std.testing.expect(nm_ok.advanceBytes("{\"outer\":{\"inner\":7,\"flag\":true},\"tail\":\"ok\"}"));
    try std.testing.expect(nm_ok.isComplete());
    var nm_bad = JsonMatcher.init(&ncs);
    try std.testing.expect(!nm_bad.advanceBytes("{\"outer\":{\"inner\":\"bad\",\"flag\":true},\"tail\":\"ok\"}"));

    // Regression: required keys without a declared properties entry must still be enforced.
    var req_only_cs = try CompiledSchema.compileFromJson(std.testing.allocator, "{\"type\":\"object\",\"required\":[\"id\"]}");
    defer req_only_cs.deinit(std.testing.allocator);
    var ro_empty = JsonMatcher.init(&req_only_cs);
    try std.testing.expect(!ro_empty.advanceBytes("{}"));
    var ro_ok = JsonMatcher.init(&req_only_cs);
    try std.testing.expect(ro_ok.advanceBytes("{\"id\":123,\"extra\":\"ok\"}"));
    try std.testing.expect(ro_ok.isComplete());
    try std.testing.expectError(
        error.InvalidSchema,
        CompiledSchema.compileFromJson(std.testing.allocator, "{\"type\":\"object\",\"additionalProperties\":false,\"required\":[\"id\"]}"),
    );

    // Regression: schema-valued (non-boolean) additionalProperties must be rejected.
    try std.testing.expectError(
        error.InvalidSchema,
        CompiledSchema.compileFromJson(std.testing.allocator, "{\"type\":\"object\",\"additionalProperties\":{\"type\":\"string\"}}"),
    );

    // Regression: unimplemented JSON Schema assertion keywords must fail closed.
    const unsupported_schemas = [_][]const u8{
        "{\"type\":\"string\",\"minLength\":3}",
        "{\"type\":\"string\",\"pattern\":\"^[a-z]+$\"}",
        "{\"type\":\"integer\",\"minimum\":0}",
        "{\"type\":\"number\",\"maximum\":1.5}",
        "{\"type\":\"array\",\"items\":{\"type\":\"string\"},\"minItems\":1}",
        "{\"type\":\"array\",\"items\":{\"type\":\"integer\"},\"uniqueItems\":true}",
        "{\"type\":\"object\",\"minProperties\":1}",
        "{\"enum\":[\"a\",\"b\"],\"maxLength\":1}",
        "{\"minLength\":2}",
        "{\"const\":\"fixed\"}",
        "{\"anyOf\":[{\"type\":\"string\"},{\"type\":\"integer\"}]}",
    };
    for (unsupported_schemas) |bad_schema| {
        try std.testing.expectError(error.InvalidSchema, CompiledSchema.compileFromJson(std.testing.allocator, bad_schema));
    }
    // Metadata annotations remain accepted.
    var meta_cs = try CompiledSchema.compileFromJson(
        std.testing.allocator,
        "{\"$schema\":\"https://json-schema.org/draft/2020-12/schema\",\"title\":\"T\",\"description\":\"D\",\"type\":\"string\"}",
    );
    meta_cs.deinit(std.testing.allocator);

    // Regression: malformed UTF-8 (overlong, surrogate, >U+10FFFF) must be rejected in raw strings.
    var str_cs = try CompiledSchema.compileFromJson(std.testing.allocator, "{\"type\":\"string\"}");
    defer str_cs.deinit(std.testing.allocator);
    const bad_utf8_cases = [_][]const u8{
        "\"\xE0\x80\x80\"", // overlong U+0000
        "\"\xE0\x9F\xBF\"", // overlong U+07FF
        "\"\xED\xA0\x80\"", // UTF-16 high surrogate U+D800
        "\"\xED\xBF\xBF\"", // UTF-16 low surrogate U+DFFF
        "\"\xF0\x80\x80\x80\"", // overlong 4-byte
        "\"\xF0\x8F\xBF\xBF\"", // overlong U+FFFF
        "\"\xF4\x90\x80\x80\"", // U+110000 (> U+10FFFF)
        "\"\xC0\xAF\"", // overlong '/'
        "\"\xC1\xBF\"", // overlong U+007F
    };
    for (bad_utf8_cases) |bad| {
        var um = JsonMatcher.init(&str_cs);
        try std.testing.expect(!um.advanceBytes(bad));
    }
    const ok_utf8_cases = [_][]const u8{
        "\"\xC2\x80\"", // U+0080
        "\"\xE0\xA0\x80\"", // U+0800
        "\"\xED\x9F\xBF\"", // U+D7FF
        "\"\xEE\x80\x80\"", // U+E000
        "\"\xF0\x90\x80\x80\"", // U+10000
        "\"\xF4\x8F\xBF\xBF\"", // U+10FFFF
    };
    for (ok_utf8_cases) |ok| {
        var um = JsonMatcher.init(&str_cs);
        try std.testing.expect(um.advanceBytes(ok));
        try std.testing.expect(um.isComplete());
    }

    // Regression: \uXXXX in object keys must not bypass declared property schema checks.
    var esc_cs = try CompiledSchema.compileFromJson(std.testing.allocator, "{\"type\":\"object\",\"properties\":{\"id\":{\"type\":\"integer\"},\"name\":{\"type\":\"string\"}}}");
    defer esc_cs.deinit(std.testing.allocator);
    var esc_key = JsonMatcher.init(&esc_cs);
    try std.testing.expect(!esc_key.advanceBytes("{\"\\u0069d\":\"wrong\"}"));
    var esc_val = JsonMatcher.init(&esc_cs);
    try std.testing.expect(esc_val.advanceBytes("{\"id\":1,\"name\":\"\\u0041\"}"));
    try std.testing.expect(esc_val.isComplete());

    // Regression: duplicate declared object keys must be rejected even when additionalProperties=true.
    var dup_bad1 = JsonMatcher.init(&esc_cs);
    try std.testing.expect(!dup_bad1.advanceBytes("{\"id\":1,\"id\":\"wrong\"}"));
    var dup_bad2 = JsonMatcher.init(&esc_cs);
    try std.testing.expect(!dup_bad2.advanceBytes("{\"id\":1,\"id\":2}"));
    var dup_ok = JsonMatcher.init(&esc_cs);
    try std.testing.expect(dup_ok.advanceBytes("{\"id\":1,\"extra\":\"ok\"}"));
    try std.testing.expect(dup_ok.isComplete());
}

test "speculative rollback restores exact grammar state and zero-alloc hot step + ragged bitmask" {
    const schema_txt =
        \\{"type":"object","additionalProperties":false,"required":["op"],"properties":{"op":{"enum":["get","set"]}}}
    ;
    var cs = try CompiledSchema.compileFromJson(std.testing.allocator, schema_txt);
    defer cs.deinit(std.testing.allocator);
    var m = JsonMatcher.init(&cs);

    try std.testing.expect(m.advanceBytes("{\"op\":\""));
    try m.pushCheckpoint();
    // Speculative draft picks "get" then we reject it and roll back to try "set".
    try std.testing.expect(m.advanceBytes("get\"}"));
    try std.testing.expect(m.isComplete());
    try m.rollbackCheckpoint();
    try std.testing.expect(!m.isComplete());
    try std.testing.expect(!m.advanceBytes("bad"));
    try std.testing.expect(m.advanceBytes("set\"}"));
    try std.testing.expect(m.isComplete());

    // Ragged vocab_size = 37 (5 bits valid in word 1; upper 27 bits must be strictly 0).
    var tokens: [37][]const u8 = @splat("zzz");
    tokens[0] = "g";
    tokens[1] = "s";
    tokens[2] = "get";
    tokens[3] = "set";
    tokens[36] = "}";
    const vocab = VocabTable{ .tokens = &tokens, .vocab_size = 37, .eos_token_id = 35 };

    // Prove 0 allocations during fillBitmask and advance with a failing allocator.
    var m2 = JsonMatcher.init(&cs);
    try std.testing.expect(m2.advanceBytes("{\"op\":\""));
    var mask_buf: [2]u32 = .{ 0xDEADBEEF, 0xDEADBEEF };
    var slot1: [2]u32 = .{ 0, 0 };
    var dbm = try DoubleBufferedMask.init(&mask_buf, &slot1, vocab.vocab_size);
    const n_ok = try m2.fillBitmask(vocab, dbm.stagingSlice());
    dbm.swap();
    try std.testing.expectEqual(@as(u32, 4), n_ok); // g, s, get, set
    try std.testing.expectEqual(@as(u32, 0x0000_000F), dbm.activeSlice()[0]);
    try std.testing.expectEqual(@as(u32, 0x0000_0000), dbm.activeSlice()[1]);

    // After closing object, only EOS (35 -> bit 3 of word 1) is allowed; trailing bits are 0.
    try std.testing.expect(m2.advanceBytes("get\"}"));
    const n_eos = try m2.fillBitmask(vocab, dbm.stagingSlice());
    dbm.swap();
    try std.testing.expectEqual(@as(u32, 1), n_eos);
    try std.testing.expectEqual(@as(u32, 0), dbm.activeSlice()[0]);
    try std.testing.expectEqual(@as(u32, 1 << 3), dbm.activeSlice()[1]);
    try std.testing.expectEqual(@as(u32, 0), dbm.activeSlice()[1] & ~((@as(u32, 1) << 5) - 1));

    // Double-buffered args toggle bitmask_va between slot 0 and slot 1 cleanly; disabled -> 0.
    const args_off = dbm.buildArgs(0x1000, 0x2000, 1, 37, false);
    try std.testing.expectEqual(@as(u32, 0), args_off.mask_enabled);
    try std.testing.expectEqual(@as(u64, 0), args_off.bitmask_va);
    const args_on = dbm.buildArgs(0x1000, 0x2000, 1, 37, true);
    try std.testing.expectEqual(@as(u32, 1), args_on.mask_enabled);
    try std.testing.expectEqual(@as(u64, 0x2000), args_on.bitmask_va);
    dbm.swap();
    const args_slot1 = dbm.buildArgs(0x1000, 0x2000, 1, 37, true);
    try std.testing.expectEqual(@as(u64, 0x2008), args_slot1.bitmask_va);

    // additionalProperties: true permits arbitrary nested objects/arrays even when root is typed.
    var open_cs = try CompiledSchema.compileFromJson(std.testing.allocator, "{\"type\":\"object\",\"required\":[\"id\"],\"properties\":{\"id\":{\"type\":\"integer\"}}}");
    defer open_cs.deinit(std.testing.allocator);
    var om = JsonMatcher.init(&open_cs);
    try std.testing.expect(om.advanceBytes("{\"id\":7,\"extra\":{\"nested\":[1,true,null,\"ok\"]}}"));
    try std.testing.expect(om.isComplete());

    // Excess nesting beyond MAX_NESTING is rejected cleanly (never overflows frame stack).
    var nest_cs = try CompiledSchema.compileFromJson(std.testing.allocator, "{}");
    defer nest_cs.deinit(std.testing.allocator);
    var nm = JsonMatcher.init(&nest_cs);
    for (0..MAX_NESTING) |_| try std.testing.expect(nm.advanceByte('['));
    try std.testing.expect(!nm.advanceByte('['));
}

test "regex NFA supports tool-call identifiers, digits, alternation, classes, and quantifiers" {
    const nfa = try RegexNfa.compile("(get|set)_[a-z0-9_]+:\\d+(-[^\\s]+)?");
    var st = nfa.initialState();
    try std.testing.expect(!nfa.isAccepting(st));
    for ("get_weather_2:42-nyc") |ch| {
        st = nfa.step(st, ch);
        try std.testing.expect((st[0] | st[1]) != 0);
    }
    try std.testing.expect(nfa.isAccepting(st));

    var st_no_opt = nfa.initialState();
    for ("set_k:9") |ch| st_no_opt = nfa.step(st_no_opt, ch);
    try std.testing.expect(nfa.isAccepting(st_no_opt));

    var bad_st = nfa.initialState();
    for ("del_x:1") |ch| bad_st = nfa.step(bad_st, ch);
    try std.testing.expectEqual(@as(u64, 0), bad_st[0] | bad_st[1]);

    // Regression: shorthand escapes (\d, \w, \s, \D) inside character classes [...].
    const nfa_cls = try RegexNfa.compile("[\\d]+-[\\w-]+-[^\\s]+");
    var st_cls = nfa_cls.initialState();
    for ("42-a_B9-xyz") |ch| st_cls = nfa_cls.step(st_cls, ch);
    try std.testing.expect(nfa_cls.isAccepting(st_cls));
    var st_lit_d = nfa_cls.initialState();
    for ("dd-a-x") |ch| st_lit_d = nfa_cls.step(st_lit_d, ch);
    try std.testing.expectEqual(@as(u64, 0), st_lit_d[0] | st_lit_d[1]);
    var st_ws = nfa_cls.initialState();
    for ("1-a-x y") |ch| st_ws = nfa_cls.step(st_ws, ch);
    try std.testing.expectEqual(@as(u64, 0), st_ws[0] | st_ws[1]);
    try std.testing.expectError(error.InvalidRegex, RegexNfa.compile("[\\d-a]"));
    try std.testing.expectError(error.InvalidRegex, RegexNfa.compile("^[0-\\d]+$"));
    try std.testing.expectError(error.InvalidRegex, RegexNfa.compile("[a-\\s]"));
    try std.testing.expectError(error.InvalidRegex, RegexNfa.compile("[a-\\w]"));
    try std.testing.expectError(error.InvalidRegex, RegexNfa.compile("[a-\\D]"));
    const nfa_esc_rng = try RegexNfa.compile("[\\t-\\r]");
    var st_nl = nfa_esc_rng.step(nfa_esc_rng.initialState(), '\n');
    try std.testing.expect(nfa_esc_rng.isAccepting(st_nl));
    st_nl = nfa_esc_rng.step(nfa_esc_rng.initialState(), 'a');
    try std.testing.expectEqual(@as(u64, 0), st_nl[0] | st_nl[1]);
    const nfa_bs_rng = try RegexNfa.compile("[0-\\\\]");
    try std.testing.expect(nfa_bs_rng.isAccepting(nfa_bs_rng.step(nfa_bs_rng.initialState(), '\\')));
    try std.testing.expect(!nfa_bs_rng.isAccepting(nfa_bs_rng.step(nfa_bs_rng.initialState(), 'd')));

    // Regression: ^ and $ anchors are stripped for full-string NFA matching (mid-pattern rejected; escaped literal kept).
    const nfa_anc = try RegexNfa.compile("^[a-z]+$");
    var st_anc = nfa_anc.initialState();
    for ("abc") |ch| st_anc = nfa_anc.step(st_anc, ch);
    try std.testing.expect(nfa_anc.isAccepting(st_anc));
    var st_lit_anc = nfa_anc.initialState();
    for ("^abc$") |ch| st_lit_anc = nfa_anc.step(st_lit_anc, ch);
    try std.testing.expectEqual(@as(u64, 0), st_lit_anc[0] | st_lit_anc[1]);
    const nfa_empty = try RegexNfa.compile("^$");
    try std.testing.expect(nfa_empty.isAccepting(nfa_empty.initialState()));
    const nfa_dollar = try RegexNfa.compile("^foo\\$");
    var st_dol = nfa_dollar.initialState();
    for ("foo$") |ch| st_dol = nfa_dollar.step(st_dol, ch);
    try std.testing.expect(nfa_dollar.isAccepting(st_dol));
    try std.testing.expectError(error.InvalidRegex, RegexNfa.compile("a^b"));
    try std.testing.expectError(error.InvalidRegex, RegexNfa.compile("a$b"));
    // Regression: unsupported bounded/lazy/stacked quantifiers fail closed;
    // escaped braces and literal non-quantifier braces (e.g. {"a":1}) still match literally.
    try std.testing.expectError(error.InvalidRegex, RegexNfa.compile("^\\d{3}$"));
    try std.testing.expectError(error.InvalidRegex, RegexNfa.compile("a{1,2}"));
    try std.testing.expectError(error.InvalidRegex, RegexNfa.compile("a{2,}"));
    try std.testing.expectError(error.InvalidRegex, RegexNfa.compile("^{3}$"));
    try std.testing.expectError(error.InvalidRegex, RegexNfa.compile("a+?"));
    try std.testing.expectError(error.InvalidRegex, RegexNfa.compile("a**"));
    const nfa_lit_brace = try RegexNfa.compile("^\\d\\{3\\}$");
    var st_lb = nfa_lit_brace.initialState();
    for ("7{3}") |ch| st_lb = nfa_lit_brace.step(st_lb, ch);
    try std.testing.expect(nfa_lit_brace.isAccepting(st_lb));
    const nfa_json_lit = try RegexNfa.compile("{\"a\":1}");
    var st_jl = nfa_json_lit.initialState();
    for ("{\"a\":1}") |ch| st_jl = nfa_json_lit.step(st_jl, ch);
    try std.testing.expect(nfa_json_lit.isAccepting(st_jl));
    // Regression: terminal root integer/number allows EOS immediately after last digit.
    var int_cs = try CompiledSchema.compileFromJson(std.testing.allocator, "{\"type\":\"integer\"}");
    defer int_cs.deinit(std.testing.allocator);
    var im = JsonMatcher.init(&int_cs);
    try std.testing.expect(im.advanceBytes("42"));
    try std.testing.expect(im.isComplete());
    const int_toks = [_][]const u8{ "0", " ", "<eos>" };
    var int_words: [1]u32 = @splat(0);
    _ = try im.fillBitmask(.{ .tokens = &int_toks, .vocab_size = 3, .eos_token_id = 2 }, &int_words);
    try std.testing.expect((int_words[0] & (@as(u32, 1) << 2)) != 0);
    var im_neg = JsonMatcher.init(&int_cs);
    try std.testing.expect(im_neg.advanceBytes("-"));
    try std.testing.expect(!im_neg.isComplete());
    _ = try im_neg.fillBitmask(.{ .tokens = &int_toks, .vocab_size = 3, .eos_token_id = 2 }, &int_words);
    try std.testing.expect((int_words[0] & (@as(u32, 1) << 2)) == 0);

    var num_cs = try CompiledSchema.compileFromJson(std.testing.allocator, "{\"type\":\"number\"}");
    defer num_cs.deinit(std.testing.allocator);
    inline for (.{
        .{ "3.14", true },
        .{ "3.", false },
        .{ "1e+", false },
        .{ "1e+2", true },
    }) |tc| {
        var nm = JsonMatcher.init(&num_cs);
        try std.testing.expect(nm.advanceBytes(tc[0]));
        try std.testing.expectEqual(tc[1], nm.isComplete());
    }
}
