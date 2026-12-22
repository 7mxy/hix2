//! Single-forward-pass System One Decision execution engine on top of LFM3 (`runner.zig`,
//! `vision.zig`, `audio.zig`), supporting CPU, Metal, and RDNA (`gfx1011`/`gfx1030`/`gfx1100`).
const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const model_config = @import("../../loader/model_config.zig");
const tokenizer_mod = @import("../../loader/tokenizer.zig");
const mm = @import("../../server/multimodal_decode.zig");
const cfgm = @import("../lfm3/config.zig");
const runner = @import("../lfm3/runner.zig");
const prep = @import("../lfm3/image_prep.zig");
const vision_mod = @import("../lfm3/vision.zig");
const audio_mod = @import("../lfm3/audio.zig");

const cal_mod = @import("calibration.zig");
const grid_mod = @import("grid.zig");
const box_mod = @import("box.zig");
const pointer_mod = @import("pointer.zig");
const parsing_mod = @import("parsing.zig");
const prompt_mod = @import("prompt.zig");

const C = cfgm.Lfm3Config;

pub const image_token_id: u32 = 125030;
pub const vision_start_id: u32 = 125009;
pub const vision_end_id: u32 = 125010;
pub const audio_token_id: u32 = 125031;

pub const DecisionHost = struct {
    ctx: *anyopaque,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    rn: *runner.Runner,
    sl_state: *const runner.SeqState,
    h_va: u64,
    img_emb_va: u64,
    img_emb_cap_tokens: usize,
    d1_groups_va: u64,
    max_chunk: u32,
    max_seq_len: u32,
    has_vision: bool,
    has_audio: bool,
    resetSlotFn: *const fn (ctx: *anyopaque) anyerror!void,
    encodeMediaFn: *const fn (
        ctx: *anyopaque,
        img: *mm.DecodedImage,
        all_items: []mm.DecodedImage,
        max_pixels: u32,
        dst_emb_va: u64,
        n_tok: u32,
        cache_base_va: u64,
        item_offsets: []const u32,
        encoded_flags: []bool,
        item_idx: usize,
    ) anyerror!void,
    copyBytesFn: *const fn (ctx: *anyopaque, dst_va: u64, src_va: u64, nbytes: usize) anyerror!void,
};

pub const ParsedDecisionRequest = struct {
    arena: std.heap.ArenaAllocator,
    state: ?std.json.Value = null,
    questions: []prompt_mod.QuestionSpec = &.{},
    state_media_markup: []const u8 = "",
    state_media: []mm.DecodedImage = &.{},
    spoken_clips: []?mm.DecodedImage = &.{},
    image_count: usize = 0,
    score_readout: prompt_mod.ScoreReadout = .median,
    abstain_below: ?f64 = null,
    set_size: ?usize = null,
    state_style: prompt_mod.StateStyle = .json_only,
    system: prompt_mod.SystemMode = .none,
    option_style: prompt_mod.OptionStyle = .desc,

    pub fn deinit(self: *ParsedDecisionRequest) void {
        const backing = self.arena.child_allocator;
        for (self.state_media) |*im| im.deinit();
        if (self.state_media.len > 0) backing.free(self.state_media);
        for (self.spoken_clips) |*sc| {
            if (sc.*) |*im| im.deinit();
        }
        if (self.spoken_clips.len > 0) backing.free(self.spoken_clips);
        self.arena.deinit();
    }
};

pub const DecisionAnswer = union(enum) {
    noul: f64,
    choice_single: struct {
        choice: []const u8,
        confidence: f64,
        keys: []const []const u8,
        probs: []f64,
    },
    choice_multiple: struct {
        choices: [][]const u8,
        keys: []const []const u8,
        probs: []f64,
    },
    score: struct {
        score: f64,
        confidence: f64,
        probs: []f64,
        legend: []const []const u8,
    },
    estimate: struct {
        number: f64,
        p10: f64,
        p90: f64,
        unit: ?[]const u8,
    },
    read: struct {
        qtype: prompt_mod.QuestionType,
        text: ?[]u8,
        span: ?[2]usize,
        found: f64,
        num_val: ?f64,
        date_val: ?[]u8,
        unit: ?[]u8,
        path: ?[]u8,
    },
    box: box_mod.BoxResult,
    boxes: box_mod.BoxesResult,
};

pub const NamedAnswer = struct {
    name: []const u8,
    ans: DecisionAnswer,
};

pub const DecisionResponse = struct {
    allocator: std.mem.Allocator,
    answers: []NamedAnswer,
    input_tokens: usize,

    pub fn deinit(self: *DecisionResponse) void {
        for (self.answers) |*na| {
            switch (na.ans) {
                .choice_single => |c| {
                    self.allocator.free(c.keys);
                    self.allocator.free(c.probs);
                },
                .choice_multiple => |c| {
                    self.allocator.free(c.keys);
                    self.allocator.free(c.choices);
                    self.allocator.free(c.probs);
                },
                .score => |s| self.allocator.free(s.probs),
                .read => |*r| {
                    if (r.text) |t| self.allocator.free(t);
                    if (r.date_val) |d| self.allocator.free(d);
                    if (r.unit) |u| self.allocator.free(u);
                    if (r.path) |p| self.allocator.free(p);
                },
                .boxes => |*b| b.deinit(self.allocator),
                .noul, .estimate, .box => {},
            }
        }
        self.allocator.free(self.answers);
    }
};

pub fn cappedImageDims(w: u32, h: u32, max_pixels: u32) struct { w: u32, h: u32 } {
    if (w == 0 or h == 0) return .{ .w = 0, .h = 0 };
    const area: u64 = @as(u64, w) * h;
    if (area <= max_pixels) return .{ .w = w, .h = h };
    const scale = @sqrt(@as(f64, @floatFromInt(max_pixels)) / @as(f64, @floatFromInt(area)));
    return .{
        .w = @max(@as(u32, 1), @as(u32, @intFromFloat(@floor(@as(f64, @floatFromInt(w)) * scale)))),
        .h = @max(@as(u32, 1), @as(u32, @intFromFloat(@floor(@as(f64, @floatFromInt(h)) * scale)))),
    };
}

pub fn tokenCountForImage(img: *const mm.DecodedImage, max_pixels: u32) u32 {
    const d = cappedImageDims(img.width, img.height, max_pixels);
    if (d.w == 0 or d.h == 0) return 0;
    return prep.tokenCount(d.w, d.h);
}

const MediaRun = struct {
    start: u32,
    len: u32,
    item_idx: usize,
    is_audio: bool,
};

fn expandTextWithMedia(
    allocator: std.mem.Allocator,
    tok: *const tokenizer_mod.BpeTokenizer,
    text: []const u8,
    media_items: []const mm.DecodedImage,
    max_pixels: u32,
    token_offset: usize,
    out_ids: *std.ArrayList(u32),
    out_runs: *std.ArrayList(MediaRun),
    item_cursor: *usize,
) !void {
    const markers = [3][]const u8{ "<|content_image|>", "<|content_audio|>", "<|content_audio_seg|>" };
    var cursor: usize = 0;
    while (cursor < text.len) {
        var next_pos: usize = text.len;
        var which: usize = 0;
        for (markers, 0..) |m, mi| {
            if (std.mem.indexOfPos(u8, text, cursor, m)) |p| {
                if (p < next_pos) {
                    next_pos = p;
                    which = mi;
                }
            }
        }
        if (next_pos > cursor) {
            const seg = try tok.encode(allocator, text[cursor..next_pos], false);
            defer allocator.free(seg);
            try out_ids.appendSlice(allocator, seg);
        }
        if (next_pos >= text.len) break;
        if (item_cursor.* >= media_items.len) return error.ImageCountMismatch;
        const idx = item_cursor.*;
        item_cursor.* += 1;
        const item = &media_items[idx];
        const is_audio = which >= 1;
        const is_seg = which == 2;
        if (is_audio) {
            const n_tok: u32 = if (is_seg) item.audio_tokens else audio_mod.tokenCount(item.audio_f32.?.len);
            if (!is_seg) try out_ids.append(allocator, vision_start_id);
            const run_start: u32 = @intCast(token_offset + out_ids.items.len);
            for (0..n_tok) |_| try out_ids.append(allocator, audio_token_id);
            if (!is_seg) try out_ids.append(allocator, vision_end_id);
            try out_runs.append(allocator, .{ .start = run_start, .len = n_tok, .item_idx = idx, .is_audio = true });
        } else {
            const n_tok = tokenCountForImage(item, max_pixels);
            try out_ids.append(allocator, vision_start_id);
            const run_start: u32 = @intCast(token_offset + out_ids.items.len);
            for (0..n_tok) |_| try out_ids.append(allocator, image_token_id);
            try out_ids.append(allocator, vision_end_id);
            try out_runs.append(allocator, .{ .start = run_start, .len = n_tok, .item_idx = idx, .is_audio = false });
        }
        cursor = next_pos + markers[which].len;
    }
}

const SlotReadKind = enum {
    noul,
    choice_single,
    choice_multiple_yesno,
    score,
    estimate,
    read_pos,
    box_present,
    box_edge,
};

const CodeSlotDesc = struct {
    q_idx: usize,
    tok_idx: usize,
    kind: SlotReadKind,
    sub_idx: usize = 0, // option index for multiple, block/edge for box/boxes
    tempered: bool,
    groups: []const prompt_mod.TokenGroup,
    owned_groups: bool = false,
};

fn buildTokenGroupsForSlot(
    allocator: std.mem.Allocator,
    tok: *const tokenizer_mod.BpeTokenizer,
    q: *const prompt_mod.QuestionSpec,
    d1_numbers: bool,
    d1_codes: u32,
    kind: SlotReadKind,
) ![]prompt_mod.TokenGroup {
    switch (kind) {
        .noul, .choice_multiple_yesno, .box_present => {
            const yn = try prompt_mod.yesNoIds(allocator, tok);
            var gs = try allocator.alloc(prompt_mod.TokenGroup, 2);
            gs[0] = .{ .ids = yn.yes, .len = yn.yes_len };
            gs[1] = .{ .ids = yn.no, .len = yn.no_len };
            return gs;
        },
        .choice_single => {
            const labels = try allocator.alloc([]const u8, q.criteria_kv.len);
            defer allocator.free(labels);
            for (q.criteria_kv, 0..) |kv, i| labels[i] = kv.key;
            return prompt_mod.singleChoiceIds(allocator, tok, labels, d1_codes);
        },
        .score => {
            return prompt_mod.scoreIds(allocator, tok, q.criteria_list.len);
        },
        .estimate => {
            const g = try q.estimateGrid();
            if (d1_numbers) {
                if (try prompt_mod.numberIds(allocator, tok, g, 1)) |ngs| return ngs;
            }
            if (g.size <= 10) return prompt_mod.scoreIds(allocator, tok, g.size);
            var labels = try allocator.alloc([]u8, g.size);
            defer {
                for (labels) |l| allocator.free(l);
                allocator.free(labels);
            }
            for (0..g.size) |i| labels[i] = try std.fmt.allocPrint(allocator, "{d}", .{i});
            return prompt_mod.singleChoiceIds(allocator, tok, labels, d1_codes);
        },
        .box_edge => {
            if (d1_numbers) {
                if (try prompt_mod.numberIds(allocator, tok, box_mod.THOUSANDTHS, 1000)) |ngs| return ngs;
            }
            var labels = try allocator.alloc([]u8, box_mod.GRID.size);
            defer {
                for (labels) |l| allocator.free(l);
                allocator.free(labels);
            }
            for (0..box_mod.GRID.size) |i| labels[i] = try std.fmt.allocPrint(allocator, "{d}", .{i});
            return prompt_mod.singleChoiceIds(allocator, tok, labels, d1_codes);
        },
        .read_pos => return allocator.alloc(prompt_mod.TokenGroup, 0),
    }
}

fn d1AttnModeCode(attn: model_config.D1AttentionKind) u32 {
    return switch (attn) {
        .causal => 0,
        .prompt => abi.HIX2_LFM3_D1_MASK_PROMPT,
        .set => abi.HIX2_LFM3_D1_MASK_SET,
        .state => abi.HIX2_LFM3_D1_MASK_STATE,
    };
}

pub fn execute(
    allocator: std.mem.Allocator,
    host: *const DecisionHost,
    tok: *const tokenizer_mod.BpeTokenizer,
    mc: *const model_config.ModelConfig,
    cal: ?*const cal_mod.Calibration,
    req: *ParsedDecisionRequest,
) !DecisionResponse {
    for (req.questions) |q| {
        if ((q.qtype == .box or q.qtype == .boxes) and req.image_count != 1) {
            return error.InvalidMediaPayload;
        }
        if (q.qtype == .boxes and q.boxesBlocks() > prompt_mod.mostBlocks(mc.d1_prompt)) {
            return error.InvalidJsonBody;
        }
    }

    const answers = try allocator.alloc(NamedAnswer, req.questions.len);
    for (answers) |*na| na.* = .{ .name = "", .ans = .{ .noul = 0.0 } };
    errdefer {
        for (answers) |*na| {
            switch (na.ans) {
                .choice_single => |c| {
                    allocator.free(c.keys);
                    allocator.free(c.probs);
                },
                .choice_multiple => |c| {
                    allocator.free(c.keys);
                    allocator.free(c.choices);
                    allocator.free(c.probs);
                },
                .score => |s| allocator.free(s.probs),
                .read => |*r| {
                    if (r.text) |t| allocator.free(t);
                    if (r.date_val) |d| allocator.free(d);
                    if (r.unit) |u| allocator.free(u);
                    if (r.path) |p| allocator.free(p);
                },
                .boxes => |*b| b.deinit(allocator),
                .noul, .estimate, .box => {},
            }
        }
        allocator.free(answers);
    }

    // Pre-build prefix & all question suffix layouts
    const bos_str = if (mc.bos_token_id != null) prompt_mod.BOS_LFM3 else "";
    const pref = try prompt_mod.buildPrefixText(
        allocator,
        tok,
        bos_str,
        req.state,
        req.state_style,
        req.system,
        req.state_media_markup,
    );
    defer {
        allocator.free(pref.prefix);
        if (pref.state_block_raw) |b| allocator.free(b);
        allocator.free(pref.state_text_raw);
        allocator.free(pref.tail_escaped);
        allocator.free(pref.boundaries);
    }

    // Track total state media items + offsets inside img_emb for cross-chunk cache
    const total_media_cnt = req.state_media.len + blk_sc: {
        var c: usize = 0;
        for (req.spoken_clips) |sc| if (sc != null) {
            c += 1;
        };
        break :blk_sc c;
    };
    const all_media = try allocator.alloc(mm.DecodedImage, total_media_cnt);
    defer allocator.free(all_media);
    const media_offsets = try allocator.alloc(u32, total_media_cnt);
    defer allocator.free(media_offsets);
    const media_encoded = try allocator.alloc(bool, total_media_cnt);
    defer allocator.free(media_encoded);
    @memset(media_encoded, false);

    var m_tok_off: u32 = 0;
    for (req.state_media, 0..) |im, i| {
        all_media[i] = im;
        media_offsets[i] = m_tok_off;
        m_tok_off += if (im.audio_f32 != null)
            (if (im.is_seg) im.audio_tokens else audio_mod.tokenCount(im.audio_f32.?.len))
        else
            tokenCountForImage(&im, mc.d1_vision_max_pixels);
    }
    var spoken_media_idx = try allocator.alloc(?usize, req.questions.len);
    defer allocator.free(spoken_media_idx);
    {
        var nxt = req.state_media.len;
        for (req.spoken_clips, 0..) |sc, qi| {
            if (sc) |im| {
                all_media[nxt] = im;
                media_offsets[nxt] = m_tok_off;
                m_tok_off += audio_mod.tokenCount(im.audio_f32.?.len);
                spoken_media_idx[qi] = nxt;
                nxt += 1;
            } else {
                spoken_media_idx[qi] = null;
            }
        }
    }
    if (m_tok_off > host.img_emb_cap_tokens) return error.TooManyImageTokens;

    var layouts = try allocator.alloc(prompt_mod.SuffixLayout, req.questions.len);
    var laid: usize = 0;
    defer {
        for (layouts[0..laid]) |*l| l.deinit(allocator);
        allocator.free(layouts);
    }
    for (req.questions, 0..) |*q, i| {
        layouts[i] = try prompt_mod.suffixLayout(
            allocator,
            tok,
            q,
            prompt_mod.LFM3_LEAD,
            mc.d1_numbers,
            mc.d1_codes,
            mc.d1_prompt,
            req.option_style,
        );
        laid += 1;
    }

    const q_header: []const u8 = if (req.state == null or req.state.? == .null) "" else "QUESTION:\n";
    const step_n: usize = if (mc.d1_attention == .set) (req.set_size orelse mc.d1_set_size) else 1;
    const step = @max(@as(usize, 1), step_n);
    const d1_mode_code = d1AttnModeCode(mc.d1_attention);

    var total_input_tokens: usize = 0;

    // Pre-extract text prefix before tail_escaped when Read pointer is needed
    const prefix_pre_len = if (req.state == null or req.state.? == .null)
        pref.prefix.len
    else
        pref.prefix.len - pref.tail_escaped.len;

    var logits_host: []f32 = &.{};
    defer if (logits_host.len > 0) allocator.free(logits_host);

    var chunk_start: usize = 0;
    while (chunk_start < req.questions.len) {
        const chunk_end = @min(req.questions.len, chunk_start + step);
        const n_chunk = chunk_end - chunk_start;

        var ids = std.ArrayList(u32).empty;
        defer ids.deinit(allocator);
        var groups = std.ArrayList(i32).empty;
        defer groups.deinit(allocator);
        var media_runs = std.ArrayList(MediaRun).empty;
        defer media_runs.deinit(allocator);

        // Tokenize state prefix with media markers
        var state_cur: usize = 0;
        if (prefix_pre_len > 0) {
            try expandTextWithMedia(allocator, tok, pref.prefix[0..prefix_pre_len], all_media, mc.d1_vision_max_pixels, 0, &ids, &media_runs, &state_cur);
        }
        const tok_state_start = ids.items.len;
        if (pref.prefix.len > prefix_pre_len) {
            const tail_enc = try tok.encode(allocator, pref.prefix[prefix_pre_len..], false);
            defer allocator.free(tail_enc);
            try ids.appendSlice(allocator, tail_enc);
        }
        const state_len = ids.items.len;
        if (state_len == 0) return error.InvalidPromptLength;
        for (0..state_len) |_| try groups.append(allocator, -1);

        // Check if any Read question in chunk needs StatePositions
        var has_read = false;
        for (req.questions[chunk_start..chunk_end]) |*q| if (q.isRead()) {
            has_read = true;
            break;
        };

        var state_pos_opt: ?pointer_mod.StatePositions = null;
        defer if (state_pos_opt) |*sp| sp.deinit();
        if (has_read) {
            var sp_offs = try allocator.alloc(?[2]usize, state_len);
            errdefer allocator.free(sp_offs);
            var sp_valid = try allocator.alloc(bool, state_len);
            errdefer allocator.free(sp_valid);
            @memset(sp_offs, null);
            @memset(sp_valid, false);
            sp_valid[0] = true; // token 0 = nothing readout

            var last_valid: usize = 0;
            if (req.state != null and req.state.? != .null and pref.tail_escaped.len > 0) {
                const tail_enc = try prompt_mod.encodeWithByteOffsets(allocator, tok, pref.tail_escaped);
                defer allocator.free(tail_enc.ids);
                defer allocator.free(tail_enc.spans);
                // bisect_right(boundaries, state_text_raw.len) - 1
                var lo_b: usize = 0;
                var hi_b: usize = pref.boundaries.len;
                while (lo_b < hi_b) {
                    const mid = lo_b + (hi_b - lo_b) / 2;
                    if (pref.boundaries[mid] <= pref.state_text_raw.len) lo_b = mid + 1 else hi_b = mid;
                }
                const stop_byte = lo_b - 1;
                for (tail_enc.spans, 0..) |sp, ti| {
                    const dst_i = tok_state_start + ti;
                    if (dst_i == 0 or dst_i >= state_len) continue;
                    const hi_clamped = @min(sp.end, stop_byte);
                    if (sp.start < hi_clamped and
                        std.mem.trim(u8, pref.tail_escaped[hi_clamped..sp.end], " \t\r\n").len == 0)
                    {
                        const left = pref.boundaries[sp.start];
                        const right = pref.boundaries[hi_clamped];
                        if (left < right and right <= pref.state_text_raw.len and
                            std.mem.trim(u8, pref.state_text_raw[left..right], " \t\r\n").len > 0)
                        {
                            sp_offs[dst_i] = .{ left, right };
                            sp_valid[dst_i] = true;
                            last_valid = dst_i;
                        }
                    }
                }
            }
            const is_json_only_obj = req.state != null and req.state.? != .null and req.state.? != .string and req.state_style != .sections;
            const paths = if (is_json_only_obj)
                try @import("json_spans.zig").stringPaths(allocator, pref.state_text_raw)
            else
                try allocator.alloc(@import("json_spans.zig").StringPath, 0);

            state_pos_opt = pointer_mod.StatePositions{
                .allocator = allocator,
                .text = try allocator.dupe(u8, pref.state_text_raw),
                .offsets = sp_offs,
                .paths = paths,
                .valid = sp_valid,
                .pointer_len = last_valid + 1,
            };
        }

        // Tokenize each question suffix in chunk & collect slot descriptors
        var code_slots = std.ArrayList(CodeSlotDesc).empty;
        defer {
            for (code_slots.items) |cs| {
                if (cs.owned_groups) allocator.free(cs.groups);
            }
            code_slots.deinit(allocator);
        }
        const ReadPair = struct { q_idx: usize, start_tok: usize, end_tok: usize, qtype: prompt_mod.QuestionType, unit: ?[]const u8 };
        var read_pairs = std.ArrayList(ReadPair).empty;
        defer read_pairs.deinit(allocator);

        for (0..n_chunk) |k| {
            const qi = chunk_start + k;
            const q = &req.questions[qi];
            const lay = &layouts[qi];
            const q_start = ids.items.len;
            const full_suf = if (k == 0 or q_header.len == 0)
                try allocator.dupe(u8, lay.text)
            else
                try std.fmt.allocPrint(allocator, "{s}{s}", .{ q_header, lay.text });
            defer allocator.free(full_suf);

            // Replace SPOKEN_MARKER with <|content_audio|> if question is spoken
            const exp_suf = if (spoken_media_idx[qi] != null) blk_sp: {
                if (std.mem.indexOf(u8, full_suf, prompt_mod.SPOKEN_MARKER)) |mp| {
                    break :blk_sp try std.fmt.allocPrint(allocator, "{s}<|content_audio|>{s}", .{
                        full_suf[0..mp],
                        full_suf[mp + prompt_mod.SPOKEN_MARKER.len ..],
                    });
                }
                break :blk_sp try allocator.dupe(u8, full_suf);
            } else try allocator.dupe(u8, full_suf);
            defer allocator.free(exp_suf);

            var sp_cursor: usize = spoken_media_idx[qi] orelse 0;
            try expandTextWithMedia(allocator, tok, exp_suf, all_media, mc.d1_vision_max_pixels, 0, &ids, &media_runs, &sp_cursor);
            const q_end = ids.items.len;
            for (q_start..q_end) |_| try groups.append(allocator, @intCast(k + 1));

            const last_tok = q_end - 1;
            if (q.isRead()) {
                const s_tok: usize = @intCast(@as(i64, @intCast(last_tok)) + lay.offsets[0]);
                const e_tok: usize = @intCast(@as(i64, @intCast(last_tok)) + lay.offsets[1]);
                try read_pairs.append(allocator, .{ .q_idx = qi, .start_tok = s_tok, .end_tok = e_tok, .qtype = q.qtype, .unit = q.unit });
            } else if (q.qtype == .noul) {
                try code_slots.append(allocator, .{
                    .q_idx = qi,
                    .tok_idx = last_tok,
                    .kind = .noul,
                    .tempered = true,
                    .groups = try buildTokenGroupsForSlot(allocator, tok, q, mc.d1_numbers, mc.d1_codes, .noul),
                    .owned_groups = true,
                });
            } else if (q.qtype == .choice and !q.multiple) {
                try code_slots.append(allocator, .{
                    .q_idx = qi,
                    .tok_idx = last_tok,
                    .kind = .choice_single,
                    .tempered = true,
                    .groups = try buildTokenGroupsForSlot(allocator, tok, q, mc.d1_numbers, mc.d1_codes, .choice_single),
                    .owned_groups = true,
                });
            } else if (q.qtype == .choice and q.multiple) {
                const yn_gs = try buildTokenGroupsForSlot(allocator, tok, q, mc.d1_numbers, mc.d1_codes, .choice_multiple_yesno);
                var yn_owned = false;
                errdefer if (!yn_owned) allocator.free(yn_gs);
                for (0..q.criteria_kv.len) |oi| {
                    const s_tok: usize = @intCast(@as(i64, @intCast(last_tok)) + lay.offsets[oi]);
                    try code_slots.append(allocator, .{
                        .q_idx = qi,
                        .tok_idx = s_tok,
                        .kind = .choice_multiple_yesno,
                        .sub_idx = oi,
                        .tempered = false,
                        .groups = yn_gs,
                        .owned_groups = (oi == 0),
                    });
                    if (oi == 0) yn_owned = true;
                }
            } else if (q.qtype == .score) {
                try code_slots.append(allocator, .{
                    .q_idx = qi,
                    .tok_idx = last_tok,
                    .kind = .score,
                    .tempered = true,
                    .groups = try buildTokenGroupsForSlot(allocator, tok, q, mc.d1_numbers, mc.d1_codes, .score),
                    .owned_groups = true,
                });
            } else if (q.isEstimate()) {
                try code_slots.append(allocator, .{
                    .q_idx = qi,
                    .tok_idx = last_tok,
                    .kind = .estimate,
                    .tempered = false,
                    .groups = try buildTokenGroupsForSlot(allocator, tok, q, mc.d1_numbers, mc.d1_codes, .estimate),
                    .owned_groups = true,
                });
            } else if (q.qtype == .box or q.qtype == .boxes) {
                const blocks: usize = if (q.qtype == .box) 1 else q.boxesBlocks();
                const yn_gs = try buildTokenGroupsForSlot(allocator, tok, q, mc.d1_numbers, mc.d1_codes, .box_present);
                var yn_owned = false;
                errdefer if (!yn_owned) allocator.free(yn_gs);
                const edge_gs = try buildTokenGroupsForSlot(allocator, tok, q, mc.d1_numbers, mc.d1_codes, .box_edge);
                var edge_owned = false;
                errdefer if (!edge_owned) allocator.free(edge_gs);
                for (0..blocks) |bi| {
                    const base_slot = bi * 5;
                    const p_tok: usize = @intCast(@as(i64, @intCast(last_tok)) + lay.offsets[base_slot]);
                    try code_slots.append(allocator, .{
                        .q_idx = qi,
                        .tok_idx = p_tok,
                        .kind = .box_present,
                        .sub_idx = bi,
                        .tempered = false,
                        .groups = yn_gs,
                        .owned_groups = (bi == 0),
                    });
                    if (bi == 0) yn_owned = true;
                    for (1..5) |ei| {
                        const e_tok: usize = @intCast(@as(i64, @intCast(last_tok)) + lay.offsets[base_slot + ei]);
                        try code_slots.append(allocator, .{
                            .q_idx = qi,
                            .tok_idx = e_tok,
                            .kind = .box_edge,
                            .sub_idx = bi * 4 + (ei - 1),
                            .tempered = false,
                            .groups = edge_gs,
                            .owned_groups = (bi == 0 and ei == 1),
                        });
                        if (bi == 0 and ei == 1) edge_owned = true;
                    }
                }
            }
        }

        const seq_len = ids.items.len;
        total_input_tokens += seq_len;
        if (seq_len > host.max_seq_len or seq_len > host.max_chunk) return error.InvalidPromptLength;

        // Reset slot state and embed tokens
        try host.resetSlotFn(host.ctx);
        try host.rn.embed(host.arena, ids.items, host.h_va);

        // Encode & splice media into `h_va`
        const row_bytes: u64 = C.hidden * 2;
        for (media_runs.items) |mr| {
            const im = &all_media[mr.item_idx];
            const dst_emb = host.img_emb_va + @as(u64, media_offsets[mr.item_idx]) * row_bytes;
            if (!media_encoded[mr.item_idx]) {
                try host.encodeMediaFn(
                    host.ctx,
                    im,
                    all_media,
                    mc.d1_vision_max_pixels,
                    dst_emb,
                    mr.len,
                    host.img_emb_va,
                    media_offsets,
                    media_encoded,
                    mr.item_idx,
                );
            }
            try host.copyBytesFn(host.ctx, host.h_va + @as(u64, mr.start) * row_bytes, dst_emb, @as(usize, mr.len) * row_bytes);
        }

        if (d1_mode_code == abi.HIX2_LFM3_D1_MASK_SET) {
            try host.device.copyH2D(host.arena.buf, @intCast(host.d1_groups_va - host.arena.buf.va), std.mem.sliceAsBytes(groups.items));
        }

        const ref = runner.SeqRef{
            .st = host.sl_state,
            .start_pos = 0,
            .rows = @intCast(seq_len),
            .is_decode = false,
            .d1_mode = d1_mode_code,
            .d1_state_len = @intCast(state_len),
            .d1_groups_va = if (d1_mode_code == abi.HIX2_LFM3_D1_MASK_SET) host.d1_groups_va else 0,
        };
        try host.rn.forwardBatch(&.{ref}, host.h_va, null);

        // 1. Evaluate Read pointer pairs BEFORE code_slots overwrites rn.t1 / rn.n
        if (read_pairs.items.len > 0) {
            const sp = &state_pos_opt.?;
            const ptr_len = sp.pointer_len;
            const n_rq = read_pairs.items.len * 2;
            const rq_indices = try allocator.alloc(u32, n_rq);
            defer allocator.free(rq_indices);
            for (read_pairs.items, 0..) |rp, i| {
                rq_indices[i * 2] = @intCast(rp.start_tok);
                rq_indices[i * 2 + 1] = @intCast(rp.end_tok);
            }
            // rn.ma holds >= max_m * 7680 * 2 bytes, rn.n holds >= max_m * hidden * 2 bytes
            try host.rn.finalNormAsync(host.h_va, host.rn.ma, @intCast(ptr_len));
            try host.rn.gatherRows(host.arena, host.h_va, rq_indices, host.rn.t1);
            try host.rn.finalNormAsync(host.rn.t1, host.rn.n, @intCast(n_rq));
            try host.rn.sync();

            const state_f16 = try allocator.alloc(u16, ptr_len * C.hidden);
            defer allocator.free(state_f16);
            try host.device.copyD2H(std.mem.sliceAsBytes(state_f16), host.arena.buf, @intCast(host.rn.ma - host.arena.buf.va));

            const rq_f16 = try allocator.alloc(u16, n_rq * C.hidden);
            defer allocator.free(rq_f16);
            try host.device.copyD2H(std.mem.sliceAsBytes(rq_f16), host.arena.buf, @intCast(host.rn.n - host.arena.buf.va));

            const states_f32 = try allocator.alloc(f32, ptr_len * C.hidden);
            defer allocator.free(states_f32);
            for (state_f16, 0..) |hv, i| states_f32[i] = util.common.f16BitsToF32(hv);

            const rq_f32 = try allocator.alloc(f32, n_rq * C.hidden);
            defer allocator.free(rq_f32);
            for (rq_f16, 0..) |hv, i| rq_f32[i] = util.common.f16BitsToF32(hv);

            for (read_pairs.items, 0..) |rp, i| {
                const q = &req.questions[rp.q_idx];
                const sq = rq_f32[(i * 2) * C.hidden ..][0..C.hidden];
                const eq = rq_f32[(i * 2 + 1) * C.hidden ..][0..C.hidden];
                const cap = pointer_mod.spanCap(@tagName(rp.qtype));
                const ptr_res = try pointer_mod.evalPointerSpan(allocator, sq, eq, states_f32, C.hidden, sp.valid[0..ptr_len], cap);
                var tbl_b: [32]u8 = undefined;
                const tbl_name = try std.fmt.bufPrint(&tbl_b, "found:{s}", .{@tagName(rp.qtype)});
                const found = if (cal) |c| c.through(tbl_name, ptr_res.found_raw) else ptr_res.found_raw;
                const present = found >= 0.5;
                if (!present or (ptr_res.first == 0 and ptr_res.last == 0)) {
                    answers[rp.q_idx] = .{
                        .name = q.name,
                        .ans = .{ .read = .{
                            .qtype = rp.qtype,
                            .text = null,
                            .span = null,
                            .found = found,
                            .num_val = null,
                            .date_val = null,
                            .unit = if (rp.unit) |u| try allocator.dupe(u8, u) else null,
                            .path = null,
                        } },
                    };
                } else {
                    var rs = try sp.read(allocator, ptr_res.first, ptr_res.last, cap);
                    errdefer rs.deinit(allocator);
                    var num_val: ?f64 = null;
                    var date_val: ?[]u8 = null;
                    var unit_out: ?[]u8 = if (rp.unit) |u| try allocator.dupe(u8, u) else null;
                    errdefer if (unit_out) |u| allocator.free(u);
                    if (rs.text) |rt| {
                        if (rp.qtype == .number) {
                            if (unit_out == null) unit_out = try parsing_mod.writtenUnit(allocator, rt);
                            num_val = try parsing_mod.parseNumber(allocator, rt, pref.state_text_raw, rp.unit);
                        } else if (rp.qtype == .date) {
                            const pd = try parsing_mod.parseDate(allocator, rt, pref.state_text_raw);
                            date_val = pd.iso;
                        }
                    }
                    answers[rp.q_idx] = .{
                        .name = q.name,
                        .ans = .{ .read = .{
                            .qtype = rp.qtype,
                            .text = rs.text,
                            .span = rs.span,
                            .found = found,
                            .num_val = num_val,
                            .date_val = date_val,
                            .unit = unit_out,
                            .path = rs.path,
                        } },
                    };
                }
            }
        }

        // 2. Gather ONLY code_slots, project in chunks of max_batch through LM head, decode calibrated answers
        const n_code = code_slots.items.len;
        if (n_code > 0) {
            const slot_probs = try allocator.alloc([]f64, n_code);
            var probs_filled: usize = 0;
            defer {
                for (slot_probs[0..probs_filled]) |p| allocator.free(p);
                allocator.free(slot_probs);
            }

            const code_tok_indices = try allocator.alloc(u32, n_code);
            defer allocator.free(code_tok_indices);
            for (code_slots.items, 0..) |cs, i| code_tok_indices[i] = @intCast(cs.tok_idx);

            const batch_step: usize = @max(@as(usize, 1), host.rn.max_batch);
            const need_logits_len = batch_step * C.vocab_size;
            if (logits_host.len < need_logits_len) {
                if (logits_host.len > 0) allocator.free(logits_host);
                logits_host = try allocator.alloc(f32, need_logits_len);
            }

            var off: usize = 0;
            while (off < n_code) {
                const take = @min(batch_step, n_code - off);
                try host.rn.gatherRows(host.arena, host.h_va, code_tok_indices[off .. off + take], host.rn.t1);
                try host.rn.allLogits(host.rn.t1, @intCast(take), host.rn.logits);
                try host.rn.sync();
                try host.device.copyD2H(
                    std.mem.sliceAsBytes(logits_host[0 .. take * C.vocab_size]),
                    host.arena.buf,
                    @intCast(host.rn.logits - host.arena.buf.va),
                );
                for (0..take) |bi| {
                    const cs = &code_slots.items[off + bi];
                    const row = logits_host[bi * C.vocab_size ..][0..C.vocab_size];
                    const scores = try allocator.alloc(f64, cs.groups.len);
                    defer allocator.free(scores);
                    for (cs.groups, 0..) |g, gi| {
                        var best_s: f64 = -std.math.inf(f64);
                        for (g.ids[0..g.len]) |tid| best_s = @max(best_s, @as(f64, row[tid]));
                        scores[gi] = best_s;
                    }
                    var temp: f64 = 1.0;
                    if (cs.tempered) if (cal) |c| {
                        var bbuf: [64]u8 = undefined;
                        const bname = switch (cs.kind) {
                            .noul => "noul",
                            .choice_single => cal_mod.bucketName(&bbuf, "choice", cs.groups.len),
                            .score => cal_mod.bucketName(&bbuf, "score", cs.groups.len),
                            else => "",
                        };
                        temp = c.temperatureFor(bname);
                    };
                    slot_probs[probs_filled] = try prompt_mod.probabilitiesSoftmax(allocator, scores, temp);
                    probs_filled += 1;
                }
                off += take;
            }

            // Assemble typed / option answers per question
            var qi: usize = chunk_start;
            while (qi < chunk_end) : (qi += 1) {
                const q = &req.questions[qi];
                if (q.isRead()) continue;
                if (q.qtype == .noul) {
                    const si = findFirstSlot(code_slots.items, qi).?;
                    answers[qi] = .{ .name = q.name, .ans = .{ .noul = slot_probs[si][0] } };
                } else if (q.qtype == .choice and !q.multiple) {
                    const si = findFirstSlot(code_slots.items, qi).?;
                    const p = slot_probs[si];
                    slot_probs[si] = &.{};
                    const keys = try allocator.alloc([]const u8, q.criteria_kv.len);
                    defer allocator.free(keys);
                    var ab_idx: ?usize = null;
                    for (q.criteria_kv, 0..) |kv, idx| {
                        keys[idx] = kv.key;
                        if (req.abstain_below != null and ab_idx == null) {
                            if (try prompt_mod.isIdkText(allocator, kv.val orelse kv.key)) ab_idx = idx;
                        }
                    }
                    const pick = prompt_mod.choicePickIndex(p, ab_idx, req.abstain_below);
                    const keys_keep = try allocator.dupe([]const u8, keys);
                    answers[qi] = .{
                        .name = q.name,
                        .ans = .{ .choice_single = .{
                            .choice = q.criteria_kv[pick].key,
                            .confidence = p[pick],
                            .keys = keys_keep,
                            .probs = p,
                        } },
                    };
                } else if (q.qtype == .choice and q.multiple) {
                    const n_opts = q.criteria_kv.len;
                    const probs_out = try allocator.alloc(f64, n_opts);
                    errdefer allocator.free(probs_out);
                    var picked = std.ArrayList([]const u8).empty;
                    errdefer picked.deinit(allocator);
                    const keys_keep = try allocator.alloc([]const u8, n_opts);
                    for (code_slots.items, 0..) |cs, si| {
                        if (cs.q_idx != qi) continue;
                        const raw_p = slot_probs[si][0];
                        const cal_p = if (cal) |c| c.through("multiple", raw_p) else raw_p;
                        probs_out[cs.sub_idx] = cal_p;
                        keys_keep[cs.sub_idx] = q.criteria_kv[cs.sub_idx].key;
                        if (cal_p >= 0.5) try picked.append(allocator, q.criteria_kv[cs.sub_idx].key);
                    }
                    answers[qi] = .{
                        .name = q.name,
                        .ans = .{ .choice_multiple = .{
                            .choices = try picked.toOwnedSlice(allocator),
                            .keys = keys_keep,
                            .probs = probs_out,
                        } },
                    };
                } else if (q.qtype == .score) {
                    const si = findFirstSlot(code_slots.items, qi).?;
                    const p = slot_probs[si];
                    slot_probs[si] = &.{};
                    var best: usize = 0;
                    for (p, 0..) |pv, idx| if (pv > p[best]) {
                        best = idx;
                    };
                    answers[qi] = .{
                        .name = q.name,
                        .ans = .{ .score = .{
                            .score = prompt_mod.scoreLevel(p, req.score_readout),
                            .confidence = p[best],
                            .probs = p,
                            .legend = q.criteria_list,
                        } },
                    };
                } else if (q.isEstimate()) {
                    const si = findFirstSlot(code_slots.items, qi).?;
                    const g = try q.estimateGrid();
                    const est = g.read(slot_probs[si], cal);
                    answers[qi] = .{
                        .name = q.name,
                        .ans = .{ .estimate = .{ .number = est.median, .p10 = est.p10, .p90 = est.p90, .unit = q.unit } },
                    };
                } else if (q.qtype == .box) {
                    const s0 = findFirstSlot(code_slots.items, qi).?;
                    const edges = [4][]const f64{ slot_probs[s0 + 1], slot_probs[s0 + 2], slot_probs[s0 + 3], slot_probs[s0 + 4] };
                    const br = try box_mod.answer(allocator, slot_probs[s0][0], edges, cal, mc.d1_box_edges);
                    answers[qi] = .{ .name = q.name, .ans = .{ .box = br } };
                } else if (q.qtype == .boxes) {
                    const s0 = findFirstSlot(code_slots.items, qi).?;
                    const blocks = q.boxesBlocks();
                    const pres = try allocator.alloc(f64, blocks);
                    defer allocator.free(pres);
                    const eblks = try allocator.alloc([4][]const f64, blocks);
                    defer allocator.free(eblks);
                    for (0..blocks) |bi| {
                        const bs = s0 + bi * 5;
                        pres[bi] = slot_probs[bs][0];
                        eblks[bi] = .{ slot_probs[bs + 1], slot_probs[bs + 2], slot_probs[bs + 3], slot_probs[bs + 4] };
                    }
                    const brs = try box_mod.answerMany(allocator, pres, eblks, cal, mc.d1_box_edges);
                    answers[qi] = .{ .name = q.name, .ans = .{ .boxes = brs } };
                }
            }
        }

        chunk_start = chunk_end;
    }

    return .{
        .allocator = allocator,
        .answers = answers,
        .input_tokens = total_input_tokens,
    };
}

fn findFirstSlot(slots: []const CodeSlotDesc, qi: usize) ?usize {
    for (slots, 0..) |cs, i| if (cs.q_idx == qi) return i;
    return null;
}
