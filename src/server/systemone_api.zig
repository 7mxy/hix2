//! HTTP / JSON codec for System One Decision API (`POST /v1/decisions` & `POST /decisions/v1/systemone`).
//! Routes media (`media` / `images` / spoken `instructions`) through `openai_anthropic.zig`'s shared VCN /
//! video_container / mm decoder pipeline with zero duplication.
const std = @import("std");
const api = @import("openai_anthropic.zig");
const mm = @import("multimodal_decode.zig");
const backend_mod = @import("../model/backend.zig");
const prompt_mod = @import("../model/d1/prompt.zig");
const d1_engine = @import("../model/d1/engine.zig");
const prep = @import("../model/lfm3/image_prep.zig");

pub fn parseDecisionRequest(
    allocator: std.mem.Allocator,
    body: []const u8,
    minfo: backend_mod.ModelInfo,
) !d1_engine.ParsedDecisionRequest {
    var parse_arena = std.heap.ArenaAllocator.init(allocator);
    errdefer parse_arena.deinit();
    const aa = parse_arena.allocator();

    const parsed = std.json.parseFromSlice(std.json.Value, aa, body, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidJsonBody,
    };
    if (parsed.value != .object) return error.InvalidJsonBody;
    const root = parsed.value.object;

    var req = d1_engine.ParsedDecisionRequest{ .arena = parse_arena };
    // Media slices use backing `allocator` because `DecodedImage` deinit frees with it.
    var media_list = std.ArrayList(mm.DecodedImage).empty;
    errdefer {
        for (media_list.items) |*im| im.deinit();
        media_list.deinit(allocator);
    }
    var media_markup = std.ArrayList(u8).empty;
    defer media_markup.deinit(allocator);

    const supports_vision = minfo.supports_vision;
    const supports_audio = minfo.audio_token_count != null;

    if (root.get("state")) |sv| req.state = sv;

    if (root.get("score_readout")) |srv| {
        if (srv != .string) return error.InvalidJsonBody;
        if (std.mem.eql(u8, srv.string, "median")) {
            req.score_readout = .median;
        } else if (std.mem.eql(u8, srv.string, "mean")) {
            req.score_readout = .mean;
        } else if (std.mem.eql(u8, srv.string, "argmax")) {
            req.score_readout = .argmax;
        } else {
            return error.InvalidJsonBody;
        }
    }
    if (root.get("abstain_below")) |abv| {
        if (abv != .null) {
            const f = jsonF64(abv) orelse return error.InvalidJsonBody;
            if (!(f > 0.0 and f <= 1.0)) return error.InvalidJsonBody;
            req.abstain_below = f;
        }
    }
    if (root.get("set_size")) |ssv| {
        if (ssv != .null) {
            if (ssv != .integer or ssv.integer < 1) return error.InvalidJsonBody;
            req.set_size = @intCast(ssv.integer);
        }
    }
    if (root.get("state_style")) |stsv| {
        if (stsv != .string) return error.InvalidJsonBody;
        if (std.mem.eql(u8, stsv.string, "json_only")) {
            req.state_style = .json_only;
        } else if (std.mem.eql(u8, stsv.string, "json")) {
            req.state_style = .json;
        } else if (std.mem.eql(u8, stsv.string, "sections")) {
            req.state_style = .sections;
        } else {
            return error.InvalidJsonBody;
        }
    }
    if (root.get("system")) |sysv| {
        if (sysv != .string) return error.InvalidJsonBody;
        if (std.mem.eql(u8, sysv.string, "d1")) {
            req.system = .d1;
        } else if (std.mem.eql(u8, sysv.string, "none")) {
            req.system = .none;
        } else {
            return error.InvalidJsonBody;
        }
    }
    if (root.get("option_style")) |osv| {
        if (osv != .string) return error.InvalidJsonBody;
        if (std.mem.eql(u8, osv.string, "name_desc")) {
            req.option_style = .name_desc;
        } else if (std.mem.eql(u8, osv.string, "desc")) {
            req.option_style = .desc;
        } else {
            return error.InvalidJsonBody;
        }
    }

    // Parse `media` (or `images` alias) through shared VCN / video_container / mm decoder
    const media_val = root.get("media") orelse root.get("images");
    if (media_val) |mv| {
        if (mv != .array) return error.InvalidJsonBody;
        for (mv.array.items) |item| {
            try api.appendDecisionMediaItem(
                allocator,
                item,
                &media_markup,
                &media_list,
                minfo.has_vcn,
                supports_vision,
                supports_audio,
            );
        }
        try api.groupDecisionVideo(allocator, &media_markup, &media_list);
    }

    // Apply D1 vision max pixel check on RGB items so aspect & dimensions validate early
    for (media_list.items) |*im| {
        if (im.audio_f32 == null) {
            req.image_count += 1;
            const d = d1_engine.cappedImageDims(im.width, im.height, minfo.d1_vision_max_pixels);
            if (d.w > 0 and d.h > 0 and im.rgb.len > 0 and (d.w != im.width or d.h != im.height)) {
                const resized = try prep.resizeBicubic(allocator, im.rgb, im.width, im.height, d.w, d.h);
                allocator.free(im.rgb);
                im.rgb = resized;
                im.width = d.w;
                im.height = d.h;
            }
            if (im.second) |sec| {
                const d2 = d1_engine.cappedImageDims(sec.width, sec.height, minfo.d1_vision_max_pixels);
                if (d2.w > 0 and d2.h > 0 and sec.rgb.len > 0 and (d2.w != sec.width or d2.h != sec.height)) {
                    const resized2 = try prep.resizeBicubic(allocator, sec.rgb, sec.width, sec.height, d2.w, d2.h);
                    allocator.free(sec.rgb);
                    sec.rgb = resized2;
                    sec.width = d2.w;
                    sec.height = d2.h;
                }
            }
        }
    }

    const qs_val = root.get("questions") orelse return error.InvalidJsonBody;
    if (qs_val != .object or qs_val.object.count() == 0) return error.InvalidJsonBody;

    const q_count = qs_val.object.count();
    const qs = try aa.alloc(prompt_mod.QuestionSpec, q_count);
    const spoken_clips = try allocator.alloc(?mm.DecodedImage, q_count);
    @memset(spoken_clips, null);
    errdefer {
        for (spoken_clips) |*sc| {
            if (sc.*) |*im| im.deinit();
        }
        allocator.free(spoken_clips);
    }

    var qit = qs_val.object.iterator();
    var qi: usize = 0;
    while (qit.next()) |entry| : (qi += 1) {
        const qv = entry.value_ptr.*;
        if (qv != .object) return error.InvalidJsonBody;
        const qo = qv.object;
        const type_v = qo.get("type") orelse return error.InvalidJsonBody;
        if (type_v != .string) return error.InvalidJsonBody;
        const qtype = parseQuestionType(type_v.string) orelse return error.InvalidJsonBody;

        var spec = prompt_mod.QuestionSpec{
            .name = entry.key_ptr.*,
            .qtype = qtype,
        };

        const inst_v = qo.get("instructions") orelse return error.InvalidJsonBody;
        if (inst_v == .string) {
            if (std.mem.trim(u8, inst_v.string, " \t\r\n").len == 0) return error.InvalidJsonBody;
            spec.instructions_text = inst_v.string;
        } else if (inst_v == .object) {
            const itype = inst_v.object.get("type") orelse return error.InvalidJsonBody;
            if (itype != .string or !std.mem.eql(u8, itype.string, "audio")) return error.InvalidJsonBody;
            var tmp_p = std.ArrayList(u8).empty;
            defer tmp_p.deinit(allocator);
            var tmp_m = std.ArrayList(mm.DecodedImage).empty;
            errdefer {
                for (tmp_m.items) |*im| im.deinit();
                tmp_m.deinit(allocator);
            }
            try api.appendDecisionMediaItem(allocator, inst_v, &tmp_p, &tmp_m, minfo.has_vcn, supports_vision, supports_audio);
            if (tmp_m.items.len != 1 or tmp_m.items[0].audio_f32 == null) return error.InvalidMediaPayload;
            spoken_clips[qi] = tmp_m.items[0];
            tmp_m.deinit(allocator);
            spec.instructions_media = .{ .kind = .audio, .data = "" };
        } else {
            return error.InvalidJsonBody;
        }

        if (qo.get("multiple")) |mv| {
            if (mv == .bool) {
                if (mv.bool and qtype != .choice) return error.InvalidJsonBody;
                spec.multiple = mv.bool;
            } else return error.InvalidJsonBody;
        }

        if (qo.get("max")) |mxv| {
            if (qtype != .boxes or mxv != .integer or mxv.integer < 1 or
                @as(usize, @intCast(mxv.integer)) > prompt_mod.mostBlocks(minfo.d1_prompt))
            {
                return error.InvalidJsonBody;
            }
            spec.max_boxes = @intCast(mxv.integer);
        }

        if (qo.get("unit")) |uv| {
            if (uv == .string) spec.unit = uv.string else if (uv != .null) return error.InvalidJsonBody;
        }

        if (qo.get("range")) |rv| {
            if (qtype != .number or rv != .array or rv.array.items.len != 2) return error.InvalidJsonBody;
            const lo = jsonF64(rv.array.items[0]) orelse return error.InvalidJsonBody;
            const hi = jsonF64(rv.array.items[1]) orelse return error.InvalidJsonBody;
            if (!(lo < hi)) return error.InvalidJsonBody;
            spec.has_range = true;
            spec.low = lo;
            spec.high = hi;
            if (qo.get("step")) |stv| {
                if (stv != .null) {
                    const st = jsonF64(stv) orelse return error.InvalidJsonBody;
                    if (!(st > 0.0)) return error.InvalidJsonBody;
                    const ratio = (hi - lo) / st;
                    if (!std.math.approxEqAbs(f64, ratio, @round(ratio), 1e-6)) return error.InvalidJsonBody;
                    spec.step = st;
                }
            }
        } else if (qo.get("step") != null and qo.get("step").? != .null) {
            return error.InvalidJsonBody;
        }

        const crit_v = qo.get("criteria");
        switch (qtype) {
            .choice => {
                const cv = crit_v orelse return error.InvalidJsonBody;
                if (cv != .object or cv.object.count() == 0) return error.InvalidJsonBody;
                const kvs = try aa.alloc(prompt_mod.KVText, cv.object.count());
                var cit = cv.object.iterator();
                var ci: usize = 0;
                while (cit.next()) |ce| : (ci += 1) {
                    const vv: ?[]const u8 = switch (ce.value_ptr.*) {
                        .string => |s| s,
                        .null => null,
                        else => return error.InvalidJsonBody,
                    };
                    kvs[ci] = .{ .key = ce.key_ptr.*, .val = vv };
                }
                spec.criteria_kv = kvs;
            },
            .score => {
                const cv = crit_v orelse return error.InvalidJsonBody;
                if (cv != .array or cv.array.items.len < 2 or cv.array.items.len > 10) return error.InvalidJsonBody;
                const list = try aa.alloc([]const u8, cv.array.items.len);
                for (cv.array.items, 0..) |item, li| {
                    if (item != .string) return error.InvalidJsonBody;
                    list[li] = item.string;
                }
                spec.criteria_list = list;
            },
            .noul => {
                if (crit_v) |cv| {
                    if (cv != .null) {
                        if (cv != .object) return error.InvalidJsonBody;
                        spec.has_noul_criteria = true;
                        if (cv.object.get("true")) |tv| if (tv == .string) {
                            spec.noul_true = tv.string;
                        };
                        if (cv.object.get("false")) |fv| if (fv == .string) {
                            spec.noul_false = fv.string;
                        };
                    }
                }
            },
            else => {},
        }
        qs[qi] = spec;
    }

    req.questions = qs;
    req.state_media_markup = try aa.dupe(u8, media_markup.items);
    req.state_media = try media_list.toOwnedSlice(allocator);
    req.spoken_clips = spoken_clips;
    return req;
}

pub fn formatDecisionResponseJson(
    allocator: std.mem.Allocator,
    resp: *const d1_engine.DecisionResponse,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"answers\":{");
    for (resp.answers, 0..) |*na, i| {
        if (i > 0) try out.append(allocator, ',');
        try api.appendJsonEscaped(allocator, &out, na.name);
        try out.append(allocator, ':');
        switch (na.ans) {
            .noul => |p| try out.print(allocator, "{{\"type\":\"noul\",\"noul\":{d}}}", .{p}),
            .choice_single => |c| {
                try out.appendSlice(allocator, "{\"type\":\"choice\",\"choice\":");
                try api.appendJsonEscaped(allocator, &out, c.choice);
                try out.print(allocator, ",\"confidence\":{d},\"probabilities\":{{", .{c.confidence});
                for (c.keys, c.probs, 0..) |k, p, pi| {
                    if (pi > 0) try out.append(allocator, ',');
                    try api.appendJsonEscaped(allocator, &out, k);
                    try out.print(allocator, ":{d}", .{p});
                }
                try out.appendSlice(allocator, "}}");
            },
            .choice_multiple => |c| {
                try out.appendSlice(allocator, "{\"type\":\"choice\",\"choices\":[");
                for (c.choices, 0..) |ch, ci| {
                    if (ci > 0) try out.append(allocator, ',');
                    try api.appendJsonEscaped(allocator, &out, ch);
                }
                try out.appendSlice(allocator, "],\"probabilities\":{");
                for (c.keys, c.probs, 0..) |k, p, pi| {
                    if (pi > 0) try out.append(allocator, ',');
                    try api.appendJsonEscaped(allocator, &out, k);
                    try out.print(allocator, ":{d}", .{p});
                }
                try out.appendSlice(allocator, "}}");
            },
            .score => |s| {
                try out.print(allocator, "{{\"type\":\"score\",\"score\":{d},\"confidence\":{d},\"probabilities\":{{", .{ s.score, s.confidence });
                for (s.probs, 0..) |p, pi| {
                    if (pi > 0) try out.append(allocator, ',');
                    try out.print(allocator, "\"{d}\":{d}", .{ pi, p });
                }
                try out.appendSlice(allocator, "},\"legend\":{");
                for (s.legend, 0..) |txt, li| {
                    if (li > 0) try out.append(allocator, ',');
                    try out.print(allocator, "\"{d}\":", .{li});
                    try api.appendJsonEscaped(allocator, &out, txt);
                }
                try out.appendSlice(allocator, "}}");
            },
            .estimate => |e| {
                try out.print(allocator, "{{\"type\":\"number\",\"number\":{d},\"interval\":[{d},{d}],\"unit\":", .{ e.number, e.p10, e.p90 });
                if (e.unit) |u| try api.appendJsonEscaped(allocator, &out, u) else try out.appendSlice(allocator, "null");
                try out.append(allocator, '}');
            },
            .read => |r| {
                try out.print(allocator, "{{\"type\":\"{s}\",\"{s}\":", .{ @tagName(r.qtype), @tagName(r.qtype) });
                switch (r.qtype) {
                    .text => {
                        if (r.text) |t| try api.appendJsonEscaped(allocator, &out, t) else try out.appendSlice(allocator, "null");
                    },
                    .number => {
                        if (r.num_val) |nv| try out.print(allocator, "{d}", .{nv}) else try out.appendSlice(allocator, "null");
                    },
                    .date => {
                        if (r.date_val) |dv| try api.appendJsonEscaped(allocator, &out, dv) else try out.appendSlice(allocator, "null");
                    },
                    else => try out.appendSlice(allocator, "null"),
                }
                try out.appendSlice(allocator, ",\"span\":");
                if (r.span) |sp| try out.print(allocator, "[{d},{d}]", .{ sp[0], sp[1] }) else try out.appendSlice(allocator, "null");
                try out.print(allocator, ",\"found\":{d}", .{r.found});
                if (r.qtype != .text) {
                    try out.appendSlice(allocator, ",\"text\":");
                    if (r.text) |t| try api.appendJsonEscaped(allocator, &out, t) else try out.appendSlice(allocator, "null");
                }
                if (r.path) |p| {
                    try out.appendSlice(allocator, ",\"path\":");
                    try api.appendJsonEscaped(allocator, &out, p);
                }
                if (r.qtype == .number) {
                    try out.appendSlice(allocator, ",\"unit\":");
                    if (r.unit) |u| try api.appendJsonEscaped(allocator, &out, u) else try out.appendSlice(allocator, "null");
                }
                try out.append(allocator, '}');
            },
            .box => |b| {
                try out.appendSlice(allocator, "{\"type\":\"box\",\"box\":");
                if (b.box) |rc| {
                    try out.print(allocator, "{{\"top\":{d},\"bottom\":{d},\"left\":{d},\"right\":{d}}}", .{ rc.top, rc.bottom, rc.left, rc.right });
                } else {
                    try out.appendSlice(allocator, "null");
                }
                try out.print(allocator, ",\"found\":{d},\"confidence\":{d}}}", .{ b.found, b.confidence });
            },
            .boxes => |b| {
                try out.appendSlice(allocator, "{\"type\":\"boxes\",\"boxes\":[");
                for (b.boxes, 0..) |bx, bi| {
                    if (bi > 0) try out.append(allocator, ',');
                    try out.print(
                        allocator,
                        "{{\"box\":{{\"top\":{d},\"bottom\":{d},\"left\":{d},\"right\":{d}}},\"found\":{d},\"confidence\":{d}}}",
                        .{ bx.box.top, bx.box.bottom, bx.box.left, bx.box.right, bx.found, bx.confidence },
                    );
                }
                try out.print(allocator, "],\"count\":{d},\"at_least\":{},\"presence\":[", .{ b.count, b.at_least });
                for (b.presence, 0..) |p, pi| {
                    if (pi > 0) try out.append(allocator, ',');
                    try out.print(allocator, "{d}", .{p});
                }
                try out.appendSlice(allocator, "]}");
            },
        }
    }
    try out.print(allocator, "}},\"usage\":{{\"input_tokens\":{d},\"output_tokens\":0}}}}\n", .{resp.input_tokens});
    return out.toOwnedSlice(allocator);
}

fn parseQuestionType(s: []const u8) ?prompt_mod.QuestionType {
    if (std.mem.eql(u8, s, "noul")) return .noul;
    if (std.mem.eql(u8, s, "choice")) return .choice;
    if (std.mem.eql(u8, s, "score")) return .score;
    if (std.mem.eql(u8, s, "text")) return .text;
    if (std.mem.eql(u8, s, "number")) return .number;
    if (std.mem.eql(u8, s, "date")) return .date;
    if (std.mem.eql(u8, s, "box")) return .box;
    if (std.mem.eql(u8, s, "boxes")) return .boxes;
    return null;
}

fn jsonF64(v: std.json.Value) ?f64 {
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

test "parseDecisionRequest validates all System One question types, image/audio media, and error cases" {
    const alloc = std.testing.allocator;
    const minfo = backend_mod.ModelInfo{
        .is_d1 = true,
        .supports_vision = true,
        .audio_token_count = @import("../model/lfm3/audio.zig").tokenCount,
        .d1_vision_max_pixels = 65536,
    };
    const ppm_raw = "P6\n2 2\n255\n" ++ ([_]u8{ 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0 });
    const b64_len = std.base64.standard.Encoder.calcSize(ppm_raw.len);
    const b64_buf = try alloc.alloc(u8, b64_len);
    defer alloc.free(b64_buf);
    _ = std.base64.standard.Encoder.encode(b64_buf, ppm_raw);

    const payload = try std.fmt.allocPrint(alloc,
        \\{{
        \\  "state": {{"vendor": "Liquid", "total": "$42.50", "date": "2026-10-20"}},
        \\  "images": ["data:image/x-portable-pixmap;base64,{s}"],
        \\  "score_readout": "mean",
        \\  "abstain_below": 0.25,
        \\  "set_size": 4,
        \\  "state_style": "json",
        \\  "system": "d1",
        \\  "option_style": "name_desc",
        \\  "questions": {{
        \\    "ok": {{"type": "noul", "instructions": "Valid?", "criteria": {{"true": "yes", "false": "no"}}}},
        \\    "cat": {{"type": "choice", "instructions": "Pick", "multiple": true, "criteria": {{"a": "Alpha", "b": null}}}},
        \\    "rating": {{"type": "score", "instructions": "Rate", "criteria": ["poor", "ok", "great"]}},
        \\    "vendor": {{"type": "text", "instructions": "Vendor?"}},
        \\    "est": {{"type": "number", "instructions": "Total?", "range": [0, 100], "step": 25, "unit": "USD"}},
        \\    "num_read": {{"type": "number", "instructions": {{"type": "audio", "audio": [0.0, 0.1, -0.1, 0.0], "sampling_rate": 16000}}}},
        \\    "dt": {{"type": "date", "instructions": "Date?"}},
        \\    "obj": {{"type": "box", "instructions": "Locate logo"}},
        \\    "objs": {{"type": "boxes", "instructions": "Locate items", "max": 2}}
        \\  }}
        \\}}
    , .{b64_buf});
    defer alloc.free(payload);

    var req = try parseDecisionRequest(alloc, payload, minfo);
    defer req.deinit();

    try std.testing.expectEqual(@as(usize, 1), req.image_count);
    try std.testing.expectEqual(@as(usize, 1), req.state_media.len);
    try std.testing.expectEqualStrings("<|content_image|>", req.state_media_markup);
    try std.testing.expectEqual(prompt_mod.ScoreReadout.mean, req.score_readout);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), req.abstain_below.?, 1e-12);
    try std.testing.expectEqual(@as(?usize, 4), req.set_size);
    try std.testing.expectEqual(prompt_mod.StateStyle.json, req.state_style);
    try std.testing.expectEqual(prompt_mod.SystemMode.d1, req.system);
    try std.testing.expectEqual(prompt_mod.OptionStyle.name_desc, req.option_style);
    try std.testing.expectEqual(@as(usize, 9), req.questions.len);

    var audio_clips: usize = 0;
    for (req.spoken_clips) |sc| {
        if (sc) |im| {
            try std.testing.expect(im.audio_f32 != null);
            audio_clips += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 1), audio_clips);

    try std.testing.expectError(error.InvalidJsonBody, parseDecisionRequest(alloc, "{}", minfo));
    try std.testing.expectError(error.InvalidJsonBody, parseDecisionRequest(alloc, "{\"abstain_below\":0,\"questions\":{\"q\":{\"type\":\"noul\",\"instructions\":\"?\"}}}", minfo));
    try std.testing.expectError(error.InvalidJsonBody, parseDecisionRequest(alloc, "{\"questions\":{\"q\":{\"type\":\"number\",\"instructions\":\"?\",\"range\":[0,10],\"step\":3}}}", minfo));
    try std.testing.expectError(error.InvalidJsonBody, parseDecisionRequest(alloc, "{\"questions\":{\"q\":{\"type\":\"score\",\"instructions\":\"?\",\"criteria\":[\"only_one\"]}}}", minfo));
}

test "formatDecisionResponseJson emits System One schema across all answer variants" {
    const alloc = std.testing.allocator;
    const keys_single = try alloc.dupe([]const u8, &.{ "a", "b" });
    const keys_multi = try alloc.dupe([]const u8, &.{ "a", "b" });
    const probs_single = try alloc.dupe(f64, &.{ 0.8, 0.2 });
    const probs_multi = try alloc.dupe(f64, &.{ 0.7, 0.6 });
    const choices_m = try alloc.dupe([]const u8, &.{"a"});
    const probs_score = try alloc.dupe(f64, &.{ 0.1, 0.9 });
    const legend = [_][]const u8{ "bad", "good" };
    const presence = try alloc.dupe(f64, &.{ 0.95, 0.1 });
    const bx_entries = try alloc.alloc(@import("../model/d1/box.zig").BoxesEntry, 1);
    bx_entries[0] = .{ .box = .{ .top = 0.1, .left = 0.2, .bottom = 0.3, .right = 0.4 }, .found = 0.95, .confidence = 0.9 };

    var answers = try alloc.alloc(d1_engine.NamedAnswer, 6);
    answers[0] = .{ .name = "n", .ans = .{ .noul = 0.75 } };
    answers[1] = .{ .name = "c1", .ans = .{ .choice_single = .{ .choice = "a", .confidence = 0.8, .keys = keys_single, .probs = probs_single } } };
    answers[2] = .{ .name = "c2", .ans = .{ .choice_multiple = .{ .choices = choices_m, .keys = keys_multi, .probs = probs_multi } } };
    answers[3] = .{ .name = "sc", .ans = .{ .score = .{ .score = 1.0, .confidence = 0.9, .probs = probs_score, .legend = &legend } } };
    answers[4] = .{ .name = "est", .ans = .{ .estimate = .{ .number = 42.0, .p10 = 20.0, .p90 = 60.0, .unit = "USD" } } };
    answers[5] = .{ .name = "bxs", .ans = .{ .boxes = .{ .boxes = bx_entries, .count = 1, .at_least = false, .presence = presence } } };

    var resp = d1_engine.DecisionResponse{
        .allocator = alloc,
        .answers = answers,
        .input_tokens = 123,
    };
    defer resp.deinit();

    const json = try formatDecisionResponseJson(alloc, &resp);
    defer alloc.free(json);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"usage\":{\"input_tokens\":123,\"output_tokens\":0}") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"type\":\"noul\",\"noul\":0.75") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"choice\":\"a\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"choices\":[\"a\"]") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"legend\":{\"0\":\"bad\",\"1\":\"good\"}") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"interval\":[20,60],\"unit\":\"USD\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"count\":1,\"at_least\":false") != null);
}
