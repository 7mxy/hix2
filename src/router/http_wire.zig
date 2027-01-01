const std = @import("std");
const pd_registry = @import("../pd/registry.zig");

pub const MAX_HEADER_BYTES: usize = 64 * 1024;
pub const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;

pub const WorkerSpec = struct {
    role: pd_registry.WorkerRole,
    host: []const u8,
    port: u16,
    base_url: []const u8,
};

pub const ParseWorkerError = error{
    InvalidWorkerSpec,
    InvalidRole,
    InvalidUrl,
    InvalidPort,
};

/// Parses `--worker <role>=<url>` where `role` is `both|prefill|decode` and
/// `url` is `http://<host>:<port>[/]`.
pub fn parseWorkerSpec(raw: []const u8) ParseWorkerError!WorkerSpec {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    const eq_idx = std.mem.indexOfScalar(u8, trimmed, '=') orelse return error.InvalidWorkerSpec;
    const role_str = std.mem.trim(u8, trimmed[0..eq_idx], " \t");
    const url_raw = std.mem.trim(u8, trimmed[eq_idx + 1 ..], " \t");
    const role: pd_registry.WorkerRole = if (std.mem.eql(u8, role_str, "both"))
        .both
    else if (std.mem.eql(u8, role_str, "prefill"))
        .prefill
    else if (std.mem.eql(u8, role_str, "decode"))
        .decode
    else
        return error.InvalidRole;

    if (!std.mem.startsWith(u8, url_raw, "http://")) return error.InvalidUrl;
    var rest = url_raw["http://".len..];
    if (std.mem.endsWith(u8, rest, "/")) {
        rest = rest[0 .. rest.len - 1];
    }
    if (std.mem.indexOfScalar(u8, rest, '/') != null) return error.InvalidUrl;
    if (rest.len == 0) return error.InvalidUrl;

    var host: []const u8 = "";
    var port_str: []const u8 = "";
    if (rest[0] == '[') {
        const close_idx = std.mem.indexOfScalar(u8, rest, ']') orelse return error.InvalidUrl;
        host = rest[1..close_idx];
        if (close_idx + 1 >= rest.len or rest[close_idx + 1] != ':') return error.InvalidPort;
        port_str = rest[close_idx + 2 ..];
    } else {
        const colon_idx = std.mem.lastIndexOfScalar(u8, rest, ':') orelse return error.InvalidPort;
        host = rest[0..colon_idx];
        port_str = rest[colon_idx + 1 ..];
    }
    if (host.len == 0 or port_str.len == 0) return error.InvalidUrl;
    const port = std.fmt.parseInt(u16, port_str, 10) catch return error.InvalidPort;
    if (port == 0) return error.InvalidPort;

    const clean_url = if (std.mem.endsWith(u8, url_raw, "/")) url_raw[0 .. url_raw.len - 1] else url_raw;
    return .{
        .role = role,
        .host = host,
        .port = port,
        .base_url = clean_url,
    };
}

pub const ParsedHttpRequest = struct {
    method: []const u8,
    target: []const u8,
    path: []const u8,
    header_end: usize,
    content_length: ?usize,
    chunked: bool,
    content_type: []const u8,
    keep_alive: bool,
    expect_continue: bool = false,
};

pub const ParsedHttpResponse = struct {
    status_code: u16,
    header_end: usize,
    content_length: ?usize,
    chunked: bool,
    content_type: []const u8,
    is_sse: bool,
};

pub fn findHeaderEnd(buf: []const u8) ?usize {
    const idx = std.mem.indexOf(u8, buf, "\r\n\r\n") orelse return null;
    return idx + 4;
}

fn hasRequestLineCtlOrSpace(s: []const u8) bool {
    for (s) |b| {
        if (b <= 0x20 or b == 0x7f) return true;
    }
    return false;
}

fn hasHeaderValueCtl(s: []const u8) bool {
    for (s) |b| {
        if ((b < 0x20 and b != '\t') or b == 0x7f) return true;
    }
    return false;
}

pub fn parseRequestHeaders(buf: []const u8) !?ParsedHttpRequest {
    const header_end = findHeaderEnd(buf) orelse return null;
    const head = buf[0 .. header_end - 4];
    var lines = std.mem.splitSequence(u8, head, "\r\n");
    const req_line = lines.next() orelse return error.InvalidHttpRequest;
    var parts = std.mem.splitScalar(u8, req_line, ' ');
    const method = parts.next() orelse return error.InvalidHttpRequest;
    const target = parts.next() orelse return error.InvalidHttpRequest;
    const version = parts.next() orelse return error.InvalidHttpRequest;
    if (parts.next() != null) return error.InvalidHttpRequest;
    if (method.len == 0 or target.len == 0 or !std.mem.startsWith(u8, version, "HTTP/1.")) {
        return error.InvalidHttpRequest;
    }
    if (hasRequestLineCtlOrSpace(method) or hasRequestLineCtlOrSpace(target) or hasRequestLineCtlOrSpace(version)) {
        return error.InvalidHttpRequest;
    }

    const path = if (std.mem.indexOfScalar(u8, target, '?')) |q| target[0..q] else target;
    var content_length: ?usize = null;
    var chunked = false;
    var content_type: []const u8 = "application/json";
    var keep_alive = std.mem.eql(u8, version, "HTTP/1.1");
    var expect_continue = false;

    while (lines.next()) |line| {
        if (line.len == 0) continue;
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const name = std.mem.trim(u8, line[0..colon], " \t");
        const val = std.mem.trim(u8, line[colon + 1 ..], " \t");
        if (hasRequestLineCtlOrSpace(name) or hasHeaderValueCtl(val)) {
            return error.InvalidHttpRequest;
        }
        if (std.ascii.eqlIgnoreCase(name, "content-length")) {
            content_length = std.fmt.parseInt(usize, val, 10) catch return error.InvalidContentLength;
        } else if (std.ascii.eqlIgnoreCase(name, "transfer-encoding")) {
            if (containsIgnoreCase(val, "chunked")) chunked = true;
        } else if (std.ascii.eqlIgnoreCase(name, "content-type")) {
            content_type = val;
        } else if (std.ascii.eqlIgnoreCase(name, "expect")) {
            if (containsIgnoreCase(val, "100-continue")) expect_continue = true;
        } else if (std.ascii.eqlIgnoreCase(name, "connection")) {
            if (containsIgnoreCase(val, "close")) {
                keep_alive = false;
            } else if (containsIgnoreCase(val, "keep-alive")) {
                keep_alive = true;
            }
        }
    }

    return .{
        .method = method,
        .target = target,
        .path = path,
        .header_end = header_end,
        .content_length = content_length,
        .chunked = chunked,
        .content_type = content_type,
        .keep_alive = keep_alive,
        .expect_continue = expect_continue,
    };
}

pub fn parseResponseHeaders(buf: []const u8) !?ParsedHttpResponse {
    const header_end = findHeaderEnd(buf) orelse return null;
    const head = buf[0 .. header_end - 4];
    var lines = std.mem.splitSequence(u8, head, "\r\n");
    const status_line = lines.next() orelse return error.InvalidHttpResponse;
    var parts = std.mem.splitScalar(u8, status_line, ' ');
    const version = parts.next() orelse return error.InvalidHttpResponse;
    if (!std.mem.startsWith(u8, version, "HTTP/1.")) return error.InvalidHttpResponse;
    const code_str = parts.next() orelse return error.InvalidHttpResponse;
    const status_code = std.fmt.parseInt(u16, code_str, 10) catch return error.InvalidHttpResponse;

    var content_length: ?usize = null;
    var chunked = false;
    var content_type: []const u8 = "";

    while (lines.next()) |line| {
        if (line.len == 0) continue;
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const name = std.mem.trim(u8, line[0..colon], " \t");
        const val = std.mem.trim(u8, line[colon + 1 ..], " \t");
        if (std.ascii.eqlIgnoreCase(name, "content-length")) {
            content_length = std.fmt.parseInt(usize, val, 10) catch return error.InvalidContentLength;
        } else if (std.ascii.eqlIgnoreCase(name, "transfer-encoding")) {
            if (containsIgnoreCase(val, "chunked")) chunked = true;
        } else if (std.ascii.eqlIgnoreCase(name, "content-type")) {
            content_type = val;
        }
    }

    return .{
        .status_code = status_code,
        .header_end = header_end,
        .content_length = content_length,
        .chunked = chunked,
        .content_type = content_type,
        .is_sse = containsIgnoreCase(content_type, "text/event-stream"),
    };
}

/// Incremental HTTP/1.1 chunked transfer-encoding decoder.
/// Maintains a read cursor and line-scan cursor so callers feeding a growing
/// raw buffer scan and copy each byte at most once (O(N) total across fragmented reads).
pub const MAX_CHUNK_LINE_BYTES: usize = 4096;

pub const ChunkedDecoder = struct {
    pos: usize = 0,
    scan_pos: usize = 0,
    out: std.ArrayList(u8) = .empty,
    done: bool = false,

    pub fn deinit(self: *ChunkedDecoder, allocator: std.mem.Allocator) void {
        self.out.deinit(allocator);
    }

    /// Consumes complete chunks available in `raw[self.pos..]`.
    /// Returns `true` once the terminating `0\r\n\r\n` chunk has been consumed.
    pub fn advance(self: *ChunkedDecoder, allocator: std.mem.Allocator, raw: []const u8) !bool {
        if (self.done) return true;
        while (true) {
            const search_start = @max(self.pos, self.scan_pos);
            const line_end = std.mem.indexOfPos(u8, raw, search_start, "\r\n") orelse {
                if (raw.len -| self.pos > MAX_CHUNK_LINE_BYTES) return error.InvalidChunkedEncoding;
                self.scan_pos = if (raw.len > self.pos) raw.len - 1 else self.pos;
                return false;
            };
            if (line_end - self.pos > MAX_CHUNK_LINE_BYTES) return error.InvalidChunkedEncoding;
            const size_field = raw[self.pos..line_end];
            const semi = std.mem.indexOfScalar(u8, size_field, ';') orelse size_field.len;
            const hex = std.mem.trim(u8, size_field[0..semi], " \t");
            const chunk_len = std.fmt.parseInt(usize, hex, 16) catch return error.InvalidChunkedEncoding;
            const data_start = line_end + 2;
            if (chunk_len == 0) {
                const end_pos = std.math.add(usize, data_start, 2) catch return error.InvalidChunkedEncoding;
                if (end_pos > raw.len) return false;
                self.pos = end_pos;
                self.scan_pos = end_pos;
                self.done = true;
                return true;
            }
            const payload_end = std.math.add(usize, data_start, chunk_len) catch return error.InvalidChunkedEncoding;
            const next_pos = std.math.add(usize, payload_end, 2) catch return error.InvalidChunkedEncoding;
            if (next_pos > raw.len) return false;
            if (!std.mem.eql(u8, raw[payload_end..next_pos], "\r\n")) {
                return error.InvalidChunkedEncoding;
            }
            try self.out.appendSlice(allocator, raw[data_start..payload_end]);
            self.pos = next_pos;
            self.scan_pos = next_pos;
        }
    }

    pub fn toOwnedSlice(self: *ChunkedDecoder, allocator: std.mem.Allocator) ![]u8 {
        return try self.out.toOwnedSlice(allocator);
    }
};

/// Decodes an HTTP/1.1 chunked transfer-encoded body into a contiguous slice.
/// Returns `null` if the terminating `0\r\n\r\n` chunk has not yet arrived.
pub fn tryDecodeChunked(allocator: std.mem.Allocator, raw: []const u8) !?[]u8 {
    var dec = ChunkedDecoder{};
    defer dec.deinit(allocator);
    if (!try dec.advance(allocator, raw)) return null;
    return try dec.toOwnedSlice(allocator);
}

pub fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

/// Default completion token budget matching `openai_anthropic.zig:DEFAULT_API_MAX_TOKENS`.
pub const DEFAULT_MAX_OUTPUT_TOKENS: u64 = 16_384;

pub const PromptHints = struct {
    stream: bool = false,
    prompt_cache_key_hash: ?u64 = null,
    prefix_hash: ?u64 = null,
    estimated_prompt_tokens: u64 = 1,
    max_output_tokens: u64 = DEFAULT_MAX_OUTPUT_TOKENS,
    /// True only when the request explicitly specified a non-null completion limit.
    max_output_tokens_explicit: bool = false,
    requires_vision: bool = false,
    requires_audio: bool = false,
};

/// Conservative token budgets added per image/video/audio item when estimating
/// prompt size for `max_seq_len` compatibility and PD threshold decisions.
pub const ESTIMATED_TOKENS_PER_IMAGE: u64 = 1_024;
pub const ESTIMATED_TOKENS_PER_HIGH_RES_IMAGE: u64 = 4_096;
pub const ESTIMATED_TOKENS_PER_VIDEO: u64 = 4_096;
/// Default audio token ceiling: 60s max clip at LFM3's 12.5 tok/s encoder rate.
pub const ESTIMATED_TOKENS_PER_AUDIO: u64 = 750;
/// Conservative token rate multiplier (tok/s) when clip duration is known.
const AUDIO_TOKENS_PER_SEC_BOUND: f64 = 13.0;
/// Conservative per-message role/template framing allowance added for each
/// item in `messages` / `input` arrays (matches `appendChatTurnWithTools`).
pub const ESTIMATED_TOKENS_PER_MESSAGE_FRAME: u64 = 8;

fn jsonPosU64(obj: std.json.ObjectMap, key: []const u8) ?u64 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |i| if (i > 0) @intCast(i) else null,
        .number_string => |s| blk: {
            const p = std.fmt.parseInt(u64, s, 10) catch break :blk null;
            break :blk if (p > 0) p else null;
        },
        else => null,
    };
}

/// Estimates vision token cost for an image item using explicit `max_pixels`,
/// `width`x`height` (approx. 1024 px/token), or `detail` (`"high"` vs `"low"`),
/// falling back to `ESTIMATED_TOKENS_PER_IMAGE`.
fn estimateImageTokens(obj: std.json.ObjectMap) u64 {
    const nested: ?std.json.ObjectMap = if (obj.get("image_url")) |iu|
        (if (iu == .object) iu.object else null)
    else
        null;

    if (jsonPosU64(obj, "max_pixels") orelse (if (nested) |no| jsonPosU64(no, "max_pixels") else null)) |mp| {
        return @max(ESTIMATED_TOKENS_PER_IMAGE, mp / 1024);
    }
    const w_opt = jsonPosU64(obj, "width") orelse (if (nested) |no| jsonPosU64(no, "width") else null);
    const h_opt = jsonPosU64(obj, "height") orelse (if (nested) |no| jsonPosU64(no, "height") else null);
    if (w_opt) |w| {
        if (h_opt) |h| {
            return @max(ESTIMATED_TOKENS_PER_IMAGE, (w *| h) / 1024);
        }
    }
    const detail_val = obj.get("detail") orelse (if (nested) |no| no.get("detail") else null);
    if (detail_val) |dv| {
        if (dv == .string) {
            if (std.ascii.eqlIgnoreCase(dv.string, "high")) return ESTIMATED_TOKENS_PER_HIGH_RES_IMAGE;
            if (std.ascii.eqlIgnoreCase(dv.string, "low")) return ESTIMATED_TOKENS_PER_IMAGE;
        }
    }
    return ESTIMATED_TOKENS_PER_IMAGE;
}

fn videoFrameCount(obj: std.json.ObjectMap) u64 {
    if (obj.get("frames")) |fv| {
        if (fv == .array and fv.array.items.len > 0) return fv.array.items.len;
    }
    if (obj.get("video_url")) |vu| {
        if (vu == .object) {
            if (vu.object.get("frames")) |fv| {
                if (fv == .array and fv.array.items.len > 0) return fv.array.items.len;
            }
        }
    }
    if (obj.get("video")) |vv| {
        switch (vv) {
            .array => |va| if (va.items.len > 0) return va.items.len,
            .object => |vo| if (vo.get("frames")) |fv| {
                if (fv == .array and fv.array.items.len > 0) return fv.array.items.len;
            },
            else => {},
        }
    }
    return 0;
}

fn jsonPosF64(obj: std.json.ObjectMap, key: []const u8) ?f64 {
    const v = obj.get(key) orelse return null;
    const raw: f64 = switch (v) {
        .integer => |i| if (i > 0) @floatFromInt(i) else return null,
        .float => |f| f,
        .number_string => |s| std.fmt.parseFloat(f64, s) catch return null,
        else => return null,
    };
    if (!std.math.isFinite(raw) or raw <= 0.0) return null;
    return raw;
}

/// Estimates audio duration tokens from a base64-encoded WAV RIFF header prefix
/// (zero heap allocation). Returns `null` for non-WAV or truncated headers.
fn estimateWavBase64Tokens(b64: []const u8) ?u64 {
    const trimmed = if (std.mem.startsWith(u8, b64, "data:"))
        if (std.mem.indexOf(u8, b64, ";base64,")) |idx| b64[idx + 8 ..] else return null
    else
        b64;
    if (trimmed.len < 60) return null;
    // Decode up to 256 base64 chars -> 192 bytes (enough for RIFF/WAVE + fmt + optional junk + data header).
    var src_len = @min(trimmed.len, 256);
    src_len -= src_len % 4;
    if (src_len < 60) return null;
    var hdr_buf: [192]u8 = undefined;
    const dec = std.base64.standard.Decoder;
    const out_len = dec.calcSizeForSlice(trimmed[0..src_len]) catch return null;
    if (out_len < 44 or out_len > hdr_buf.len) return null;
    dec.decode(hdr_buf[0..out_len], trimmed[0..src_len]) catch return null;
    const hdr = hdr_buf[0..out_len];
    if (!std.mem.eql(u8, hdr[0..4], "RIFF") or !std.mem.eql(u8, hdr[8..12], "WAVE")) return null;

    var off: usize = 12;
    var byte_rate: u32 = 0;
    var data_len: u32 = 0;
    while (off + 8 <= hdr.len) {
        const chunk_id = hdr[off .. off + 4];
        const chunk_sz = std.mem.readInt(u32, hdr[off + 4 .. off + 8][0..4], .little);
        if (std.mem.eql(u8, chunk_id, "fmt ")) {
            if (off + 8 + 12 <= hdr.len) {
                byte_rate = std.mem.readInt(u32, hdr[off + 8 + 8 .. off + 8 + 12][0..4], .little);
            }
        } else if (std.mem.eql(u8, chunk_id, "data")) {
            data_len = chunk_sz;
            break;
        }
        const adv = std.math.add(usize, off + 8, chunk_sz) catch break;
        off = adv + (chunk_sz & 1);
    }
    if (byte_rate == 0 or data_len == 0) return null;
    const num = std.math.mul(u64, data_len, 13) catch return ESTIMATED_TOKENS_PER_AUDIO;
    return @max(@as(u64, 1), (num + byte_rate - 1) / byte_rate);
}

/// Estimates audio token cost using explicit duration fields (`duration`,
/// `duration_s`, `duration_sec`, `duration_seconds`), a WAV RIFF header from
/// base64 `data`/`url`, or the conservative `ESTIMATED_TOKENS_PER_AUDIO` ceiling.
fn estimateAudioTokens(obj: std.json.ObjectMap) u64 {
    const nested: ?std.json.ObjectMap = blk: {
        for ([_][]const u8{ "input_audio", "audio_url", "audio" }) |k| {
            if (obj.get(k)) |v| {
                if (v == .object) break :blk v.object;
            }
        }
        break :blk null;
    };
    for ([_][]const u8{ "duration", "duration_s", "duration_sec", "duration_seconds" }) |dk| {
        const dur_opt = jsonPosF64(obj, dk) orelse (if (nested) |no| jsonPosF64(no, dk) else null);
        if (dur_opt) |dur| {
            const raw_tok = @ceil(dur * AUDIO_TOKENS_PER_SEC_BOUND);
            if (!std.math.isFinite(raw_tok) or raw_tok <= 1.0) return 1;
            const max_f: f64 = @floatFromInt(@as(u64, std.math.maxInt(u32)));
            return @intFromFloat(@min(raw_tok, max_f));
        }
    }
    const data_str: ?[]const u8 = blk: {
        if (nested) |no| {
            if (no.get("data")) |dv| if (dv == .string) break :blk dv.string;
            if (no.get("url")) |uv| if (uv == .string) break :blk uv.string;
        }
        if (obj.get("data")) |dv| if (dv == .string) break :blk dv.string;
        if (obj.get("url")) |uv| if (uv == .string) break :blk uv.string;
        break :blk null;
    };
    if (data_str) |ds| {
        if (estimateWavBase64Tokens(ds)) |wt| return wt;
    }
    return ESTIMATED_TOKENS_PER_AUDIO;
}

fn updatePrefixHashAndBytes(val: std.json.Value, hasher: *std.hash.Wyhash, text_bytes: *u64, requires_vision: *bool, requires_audio: *bool, media_tokens: *u64) void {
    switch (val) {
        .string => |s| {
            text_bytes.* +|= s.len;
            const take = @min(s.len, 256);
            hasher.update(s[0..take]);
        },
        .array => |arr| {
            for (arr.items) |item| {
                updatePrefixHashAndBytes(item, hasher, text_bytes, requires_vision, requires_audio, media_tokens);
            }
        },
        .object => |obj| {
            var is_image = false;
            var is_video = false;
            var is_audio = false;
            if (obj.get("type")) |tv| {
                if (tv == .string) {
                    if (std.mem.eql(u8, tv.string, "image_url") or
                        std.mem.eql(u8, tv.string, "input_image") or
                        std.mem.eql(u8, tv.string, "image"))
                    {
                        is_image = true;
                    } else if (std.mem.eql(u8, tv.string, "video_url") or
                        std.mem.eql(u8, tv.string, "input_video") or
                        std.mem.eql(u8, tv.string, "video"))
                    {
                        is_video = true;
                    } else if (std.mem.eql(u8, tv.string, "input_audio") or
                        std.mem.eql(u8, tv.string, "audio_url") or
                        std.mem.eql(u8, tv.string, "audio"))
                    {
                        is_audio = true;
                    }
                }
            }
            if (obj.get("image_url") != null or obj.get("image") != null) {
                is_image = true;
            }
            if (obj.get("video_url") != null or obj.get("video") != null) {
                is_video = true;
            }
            if (obj.get("input_audio") != null or obj.get("audio_url") != null or obj.get("audio") != null) {
                is_audio = true;
            }
            if (is_video) {
                requires_vision.* = true;
                const n_frames = videoFrameCount(obj);
                if (n_frames > 0) {
                    media_tokens.* +|= @max(ESTIMATED_TOKENS_PER_VIDEO, n_frames *| ESTIMATED_TOKENS_PER_IMAGE);
                } else {
                    media_tokens.* +|= ESTIMATED_TOKENS_PER_VIDEO;
                }
            } else if (is_image) {
                requires_vision.* = true;
                media_tokens.* +|= estimateImageTokens(obj);
            } else if (is_audio) {
                requires_audio.* = true;
                media_tokens.* +|= estimateAudioTokens(obj);
            }
            if (obj.get("text")) |txt| {
                updatePrefixHashAndBytes(txt, hasher, text_bytes, requires_vision, requires_audio, media_tokens);
            }
            if (obj.get("content")) |cnt| {
                updatePrefixHashAndBytes(cnt, hasher, text_bytes, requires_vision, requires_audio, media_tokens);
            }
            if (obj.get("reasoning_content")) |rc| {
                updatePrefixHashAndBytes(rc, hasher, text_bytes, requires_vision, requires_audio, media_tokens);
            }
            if (obj.get("reasoning")) |rn| {
                updatePrefixHashAndBytes(rn, hasher, text_bytes, requires_vision, requires_audio, media_tokens);
            }
            if (obj.get("thinking")) |th| {
                updatePrefixHashAndBytes(th, hasher, text_bytes, requires_vision, requires_audio, media_tokens);
            }
            if (obj.get("tool_calls")) |tc| {
                text_bytes.* +|= jsonValueByteLen(tc);
            }
            if (obj.get("function_call")) |fc| {
                text_bytes.* +|= jsonValueByteLen(fc);
            }
            if (obj.get("arguments")) |args| {
                text_bytes.* +|= jsonValueByteLen(args);
            }
            if (obj.get("output")) |out_val| {
                text_bytes.* +|= jsonValueByteLen(out_val);
            }
        },
        else => {},
    }
}

fn jsonValueByteLen(val: std.json.Value) u64 {
    return switch (val) {
        .string => |s| s.len +| 2,
        .number_string => |s| s.len,
        .integer, .float => 8,
        .bool => 5,
        .null => 4,
        .array => |arr| blk: {
            var total: u64 = 2;
            for (arr.items) |item| {
                total +|= jsonValueByteLen(item) +| 1;
            }
            break :blk total;
        },
        .object => |obj| blk: {
            var total: u64 = 2;
            var it = obj.iterator();
            while (it.next()) |entry| {
                total +|= entry.key_ptr.len +| 4 +| jsonValueByteLen(entry.value_ptr.*);
            }
            break :blk total;
        },
    };
}

/// Caps heap memory consumed by untrusted JSON DOM parsing (e.g. structurally
/// dense request bodies that would otherwise amplify well beyond `body.len`).
const BudgetAllocator = struct {
    child: std.mem.Allocator,
    used: usize = 0,
    limit: usize,

    fn allocator(self: *BudgetAllocator) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &vtable };
    }

    const vtable: std.mem.Allocator.VTable = .{
        .alloc = allocFn,
        .resize = resizeFn,
        .remap = remapFn,
        .free = freeFn,
    };

    fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *BudgetAllocator = @ptrCast(@alignCast(ctx));
        const next = std.math.add(usize, self.used, len) catch return null;
        if (next > self.limit) return null;
        const ptr = self.child.vtable.alloc(self.child.ptr, len, alignment, ret_addr) orelse return null;
        self.used = next;
        return ptr;
    }

    fn resizeFn(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *BudgetAllocator = @ptrCast(@alignCast(ctx));
        if (new_len > buf.len) {
            const delta = new_len - buf.len;
            const next = std.math.add(usize, self.used, delta) catch return false;
            if (next > self.limit) return false;
            if (!self.child.vtable.resize(self.child.ptr, buf, alignment, new_len, ret_addr)) return false;
            self.used = next;
            return true;
        }
        if (!self.child.vtable.resize(self.child.ptr, buf, alignment, new_len, ret_addr)) return false;
        self.used -|= (buf.len - new_len);
        return true;
    }

    fn remapFn(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *BudgetAllocator = @ptrCast(@alignCast(ctx));
        if (new_len > buf.len) {
            const delta = new_len - buf.len;
            const next = std.math.add(usize, self.used, delta) catch return null;
            if (next > self.limit) return null;
            const ptr = self.child.vtable.remap(self.child.ptr, buf, alignment, new_len, ret_addr) orelse return null;
            self.used = next;
            return ptr;
        }
        const ptr = self.child.vtable.remap(self.child.ptr, buf, alignment, new_len, ret_addr) orelse return null;
        self.used -|= (buf.len - new_len);
        return ptr;
    }

    fn freeFn(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *BudgetAllocator = @ptrCast(@alignCast(ctx));
        self.used -|= buf.len;
        self.child.vtable.free(self.child.ptr, buf, alignment, ret_addr);
    }
};

pub const MAX_HINT_PARSE_BYTES: usize = 2 * 1024 * 1024;
/// Aggregate concurrent DOM-parse memory ceiling across all router handlers.
pub const MAX_GLOBAL_HINT_DOM_BYTES: u64 = 64 * 1024 * 1024;
var global_hint_dom_bytes: std.atomic.Value(u64) = .init(0);

fn reserveGlobalDomBudget(amount: usize) bool {
    const req: u64 = @intCast(amount);
    var cur = global_hint_dom_bytes.load(.acquire);
    while (true) {
        if (cur > MAX_GLOBAL_HINT_DOM_BYTES or req > MAX_GLOBAL_HINT_DOM_BYTES - cur) return false;
        if (global_hint_dom_bytes.cmpxchgWeak(cur, cur + req, .acq_rel, .acquire)) |actual| {
            cur = actual;
        } else {
            return true;
        }
    }
}

/// Streaming, low-allocation fallback extractor used when DOM parsing hits
/// `BudgetAllocator`'s cap. Preserves top-level `stream`, `prompt_cache_key`,
/// `max_output_tokens`/`max_tokens`/`max_completion_tokens`, and vision hints
/// without building a full `std.json.Value` tree.
fn extractHintsStreamingFallback(allocator: std.mem.Allocator, body: []const u8, hints: *PromptHints) void {
    var budget = BudgetAllocator{ .child = allocator, .limit = 256 * 1024 };
    const ba = budget.allocator();
    var scanner = std.json.Scanner.initCompleteInput(ba, body);
    defer scanner.deinit();

    const first = scanner.next() catch return;
    if (first != .object_begin) return;

    var saw_max_out_key = false;
    var has_max_out = false;
    var has_max_tok = false;
    var max_out_val: ?u64 = null;
    var max_tok_val: ?u64 = null;
    var max_cmp_val: ?u64 = null;

    var key_buf: [256]u8 = undefined;
    while (true) {
        const key: []const u8 = switch (readBoundedObjectKey(&scanner, ba, &key_buf)) {
            .object_end => break,
            .too_long => {
                // Scanner is now positioned exactly at the oversized key's value.
                scanner.skipValue() catch return;
                continue;
            },
            .invalid => return,
            .key => |k| k,
        };

        if (std.mem.eql(u8, key, "stream")) {
            const v = scanner.next() catch return;
            if (v == .true) {
                hints.stream = true;
            } else if (v == .false) {
                hints.stream = false;
            } else if (v == .object_begin or v == .array_begin) {
                scanner.skipValue() catch return;
            }
        } else if (std.mem.eql(u8, key, "prompt_cache_key")) {
            const v = scanner.nextAllocMax(ba, .alloc_if_needed, 4096) catch |err| switch (err) {
                error.ValueTooLong => {
                    scanner.skipValue() catch return;
                    continue;
                },
                else => return,
            };
            defer if (v == .allocated_string) ba.free(v.allocated_string);
            switch (v) {
                .string => |s| if (s.len > 0) {
                    hints.prompt_cache_key_hash = std.hash.Wyhash.hash(0, s);
                },
                .allocated_string => |s| if (s.len > 0) {
                    hints.prompt_cache_key_hash = std.hash.Wyhash.hash(0, s);
                },
                .object_begin, .array_begin => scanner.skipValue() catch return,
                else => {},
            }
        } else if (std.mem.eql(u8, key, "max_output_tokens") or
            std.mem.eql(u8, key, "max_tokens") or
            std.mem.eql(u8, key, "max_completion_tokens"))
        {
            const is_max_out = std.mem.eql(u8, key, "max_output_tokens");
            if (is_max_out) saw_max_out_key = true;
            const v = scanner.next() catch return;
            const parsed_num: ?u64 = switch (v) {
                .number => |s| std.fmt.parseInt(u64, s, 10) catch null,
                .object_begin, .array_begin => blk: {
                    scanner.skipValue() catch return;
                    break :blk null;
                },
                else => null,
            };
            if (parsed_num) |num| {
                if (num > 0) {
                    if (is_max_out) {
                        has_max_out = true;
                        max_out_val = num;
                    } else if (std.mem.eql(u8, key, "max_tokens")) {
                        has_max_tok = true;
                        max_tok_val = num;
                    } else {
                        max_cmp_val = num;
                    }
                }
            }
        } else {
            scanner.skipValue() catch return;
        }
    }

    // Match `openai_anthropic.zig`: if `max_output_tokens` is present (even null),
    // do not fall through to legacy `max_tokens` / `max_completion_tokens`.
    if (saw_max_out_key) {
        if (has_max_out) {
            hints.max_output_tokens = max_out_val.?;
            hints.max_output_tokens_explicit = true;
        }
    } else if (has_max_tok) {
        hints.max_output_tokens = max_tok_val.?;
        hints.max_output_tokens_explicit = true;
    } else if (max_cmp_val) |mv| {
        hints.max_output_tokens = mv;
        hints.max_output_tokens_explicit = true;
    }

    const media = countMediaAndTextTokensRaw(body);
    if (media.requires_vision) hints.requires_vision = true;
}

/// Single-pass, O(N), zero-allocation JSON structural scanner that:
/// - recognises media only in object-key position (`"image":`, `"video_url":`,
///   etc.) or as a `"type"` field value (never matching plain prompt text like
///   `"content":"image"`),
/// - counts elements of `"frames": [...]` and `"video": [...]` arrays in one
///   pass (no O(n^2) rescanning on nested arrays), and
/// - tracks byte lengths of base64/data-URI payloads (`"data": "..."` and
///   `"data:..."`) so they are excluded from the non-media text estimate.
fn countMediaAndTextTokensRaw(body: []const u8) struct { requires_vision: bool, requires_audio: bool, media_tokens: u64, framing_tokens: u64, non_media_bytes: usize } {
    const FrameScope = struct {
        kind: enum { obj, arr },
        /// For `obj`: expecting key next; `expect_val` after `:`.
        expect_key: bool = true,
        expect_val: bool = false,
        pending_key: enum { none, type_key, data_key, frames_key, video_key, max_pixels_key, width_key, height_key, detail_key, messages_key } = .none,
        /// True when the pending key is a media container/URL field.
        pending_is_media: bool = false,
        /// True when inside a media container/URL object or array.
        in_media_scope: bool = false,
        /// Per-object media flags so `{"type":"image_url","image_url":{...}}` counts once.
        has_image: bool = false,
        has_video: bool = false,
        has_audio: bool = false,
        max_pixels: ?u64 = null,
        img_w: ?u64 = null,
        img_h: ?u64 = null,
        detail: enum { none, low, high, other } = .none,
        /// For `arr`: frame-counting and message-framing state.
        is_frames_arr: bool = false,
        is_messages_arr: bool = false,
        elem_count: u64 = 0,
        saw_elem: bool = false,
    };

    const max_depth: usize = 128;
    var stack: [max_depth]FrameScope = undefined;
    var depth: usize = 0;

    var img_count: u64 = 0;
    var img_tokens_accum: u64 = 0;
    var vid_count: u64 = 0;
    var frame_count: u64 = 0;
    var msg_count: u64 = 0;
    var aud_count: u64 = 0;
    var media_data_bytes: usize = 0;

    var i: usize = 0;
    while (i < body.len) : (i += 1) {
        const c = body[i];
        switch (c) {
            ' ', '\t', '\r', '\n' => continue,
            '{' => {
                var child_in_media = false;
                if (depth > 0 and depth <= max_depth) {
                    const top = &stack[depth - 1];
                    if (top.kind == .arr) {
                        if (!top.saw_elem) top.saw_elem = true;
                        child_in_media = top.in_media_scope;
                    } else {
                        child_in_media = top.pending_is_media or top.in_media_scope;
                        top.expect_val = false;
                        top.pending_key = .none;
                        top.pending_is_media = false;
                    }
                }
                if (depth < max_depth) {
                    stack[depth] = .{ .kind = .obj, .expect_key = true, .in_media_scope = child_in_media };
                }
                depth +|= 1;
            },
            '}' => {
                if (depth > 0) {
                    depth -= 1;
                    if (depth < max_depth and stack[depth].kind == .obj) {
                        const closed = stack[depth];
                        if (closed.has_video) {
                            vid_count +|= 1;
                        } else if (closed.has_image) {
                            img_count +|= 1;
                            const est: u64 = if (closed.max_pixels) |mp|
                                @max(ESTIMATED_TOKENS_PER_IMAGE, mp / 1024)
                            else if (closed.img_w != null and closed.img_h != null)
                                @max(ESTIMATED_TOKENS_PER_IMAGE, (closed.img_w.? *| closed.img_h.?) / 1024)
                            else if (closed.detail == .high)
                                ESTIMATED_TOKENS_PER_HIGH_RES_IMAGE
                            else
                                ESTIMATED_TOKENS_PER_IMAGE;
                            img_tokens_accum +|= est;
                        } else if (closed.has_audio) {
                            aud_count +|= 1;
                        } else if (depth > 0 and stack[depth - 1].kind == .obj) {
                            // Propagate nested `image_url: { max_pixels, width, height, detail }` hints
                            // without letting nested values override explicit outer fields.
                            const parent = &stack[depth - 1];
                            if (parent.max_pixels == null) parent.max_pixels = closed.max_pixels;
                            if (parent.img_w == null) parent.img_w = closed.img_w;
                            if (parent.img_h == null) parent.img_h = closed.img_h;
                            if (parent.detail == .none) parent.detail = closed.detail;
                        }
                    }
                }
            },
            '[' => {
                var is_frames = false;
                var is_msgs = false;
                var child_in_media = false;
                if (depth > 0 and depth <= max_depth) {
                    const top = &stack[depth - 1];
                    if (top.kind == .arr) {
                        if (!top.saw_elem) top.saw_elem = true;
                        child_in_media = top.in_media_scope;
                    } else {
                        is_frames = (top.pending_key == .frames_key or top.pending_key == .video_key);
                        is_msgs = (depth == 1 and top.pending_key == .messages_key);
                        child_in_media = top.pending_is_media or top.in_media_scope;
                        top.expect_val = false;
                        top.pending_key = .none;
                        top.pending_is_media = false;
                    }
                }
                if (depth < max_depth) {
                    stack[depth] = .{ .kind = .arr, .is_frames_arr = is_frames, .is_messages_arr = is_msgs, .in_media_scope = child_in_media };
                }
                depth +|= 1;
            },
            ']' => {
                if (depth > 0) {
                    depth -= 1;
                    if (depth < max_depth and stack[depth].kind == .arr) {
                        const cnt = if (stack[depth].saw_elem) stack[depth].elem_count +| 1 else 0;
                        if (stack[depth].is_frames_arr) frame_count +|= cnt;
                        if (stack[depth].is_messages_arr) msg_count +|= cnt;
                    }
                }
            },
            ':' => {
                if (depth > 0 and depth <= max_depth and stack[depth - 1].kind == .obj) {
                    stack[depth - 1].expect_val = true;
                    stack[depth - 1].expect_key = false;
                }
            },
            ',' => {
                if (depth > 0 and depth <= max_depth) {
                    const top = &stack[depth - 1];
                    if (top.kind == .obj) {
                        top.expect_key = true;
                        top.expect_val = false;
                        top.pending_key = .none;
                        top.pending_is_media = false;
                    } else {
                        if (top.saw_elem) {
                            top.elem_count +|= 1;
                            top.saw_elem = false;
                        }
                    }
                }
            },
            '"' => {
                const start = i;
                i += 1;
                var has_escape = false;
                while (i < body.len) : (i += 1) {
                    if (body[i] == '\\' and i + 1 < body.len) {
                        has_escape = true;
                        i += 1;
                    } else if (body[i] == '"') {
                        break;
                    }
                }
                const str_val = if (start + 1 <= i and i <= body.len) body[start + 1 .. i] else "";
                const is_data_uri = std.mem.startsWith(u8, str_val, "data:");

                if (depth > 0 and depth <= max_depth) {
                    const top = &stack[depth - 1];
                    if (top.kind == .obj and top.expect_key) {
                        top.pending_key = .none;
                        top.pending_is_media = false;
                        if (!has_escape) {
                            if (std.mem.eql(u8, str_val, "type")) {
                                top.pending_key = .type_key;
                            } else if (std.mem.eql(u8, str_val, "data")) {
                                top.pending_key = .data_key;
                            } else if (std.mem.eql(u8, str_val, "frames")) {
                                top.pending_key = .frames_key;
                            } else if (depth == 1 and (std.mem.eql(u8, str_val, "messages") or std.mem.eql(u8, str_val, "input"))) {
                                top.pending_key = .messages_key;
                            } else if (std.mem.eql(u8, str_val, "max_pixels")) {
                                top.pending_key = .max_pixels_key;
                            } else if (std.mem.eql(u8, str_val, "width")) {
                                top.pending_key = .width_key;
                            } else if (std.mem.eql(u8, str_val, "height")) {
                                top.pending_key = .height_key;
                            } else if (std.mem.eql(u8, str_val, "detail")) {
                                top.pending_key = .detail_key;
                            } else if (std.mem.eql(u8, str_val, "image_url") or std.mem.eql(u8, str_val, "image")) {
                                top.has_image = true;
                                top.pending_is_media = true;
                            } else if (std.mem.eql(u8, str_val, "input_image")) {
                                top.pending_is_media = true;
                            } else if (std.mem.eql(u8, str_val, "video_url")) {
                                top.has_video = true;
                                top.pending_is_media = true;
                            } else if (std.mem.eql(u8, str_val, "input_video")) {
                                top.pending_is_media = true;
                            } else if (std.mem.eql(u8, str_val, "video")) {
                                top.has_video = true;
                                top.pending_key = .video_key;
                                top.pending_is_media = true;
                            } else if (std.mem.eql(u8, str_val, "input_audio") or
                                std.mem.eql(u8, str_val, "audio_url") or
                                std.mem.eql(u8, str_val, "audio"))
                            {
                                top.has_audio = true;
                                top.pending_is_media = true;
                            }
                        }
                    } else if (top.kind == .obj and top.expect_val) {
                        if (is_data_uri and (top.pending_is_media or top.in_media_scope or top.has_image or top.has_video or top.has_audio)) {
                            media_data_bytes +|= (i -| start);
                        }
                        if (top.pending_key == .type_key and !has_escape) {
                            if (std.mem.eql(u8, str_val, "image_url") or
                                std.mem.eql(u8, str_val, "input_image") or
                                std.mem.eql(u8, str_val, "image"))
                            {
                                top.has_image = true;
                            } else if (std.mem.eql(u8, str_val, "video_url") or
                                std.mem.eql(u8, str_val, "input_video") or
                                std.mem.eql(u8, str_val, "video"))
                            {
                                top.has_video = true;
                            } else if (std.mem.eql(u8, str_val, "input_audio") or
                                std.mem.eql(u8, str_val, "audio_url") or
                                std.mem.eql(u8, str_val, "audio"))
                            {
                                top.has_audio = true;
                            }
                        } else if (top.pending_key == .detail_key and !has_escape) {
                            top.detail = if (std.ascii.eqlIgnoreCase(str_val, "high"))
                                .high
                            else if (std.ascii.eqlIgnoreCase(str_val, "low"))
                                .low
                            else
                                .other;
                        } else if (top.pending_key == .data_key and !is_data_uri) {
                            media_data_bytes +|= (i -| start);
                        }
                        top.expect_val = false;
                        top.pending_key = .none;
                        top.pending_is_media = false;
                    } else if (top.kind == .arr) {
                        if (is_data_uri and top.in_media_scope) {
                            media_data_bytes +|= (i -| start);
                        }
                        top.saw_elem = true;
                    }
                }
            },
            else => {
                if (depth > 0 and depth <= max_depth) {
                    const top = &stack[depth - 1];
                    if (top.kind == .arr) {
                        top.saw_elem = true;
                    } else if (top.kind == .obj and top.expect_val) {
                        if (c >= '0' and c <= '9' and
                            (top.pending_key == .max_pixels_key or top.pending_key == .width_key or top.pending_key == .height_key))
                        {
                            const nstart = i;
                            while (i + 1 < body.len and body[i + 1] >= '0' and body[i + 1] <= '9') : (i += 1) {}
                            if (std.fmt.parseInt(u64, body[nstart .. i + 1], 10)) |num| {
                                if (num > 0) {
                                    switch (top.pending_key) {
                                        .max_pixels_key => top.max_pixels = num,
                                        .width_key => top.img_w = num,
                                        .height_key => top.img_h = num,
                                        else => {},
                                    }
                                }
                            } else |_| {}
                        }
                        top.expect_val = false;
                        top.pending_key = .none;
                        top.pending_is_media = false;
                    }
                }
            },
        }
    }

    const vid_tokens = if (frame_count > 0)
        @max(vid_count *| ESTIMATED_TOKENS_PER_VIDEO, frame_count *| ESTIMATED_TOKENS_PER_IMAGE)
    else
        vid_count *| ESTIMATED_TOKENS_PER_VIDEO;
    const media_tokens = img_tokens_accum +|
        vid_tokens +|
        aud_count *| ESTIMATED_TOKENS_PER_AUDIO;
    return .{
        .requires_vision = (img_count > 0 or vid_count > 0 or frame_count > 0),
        .requires_audio = (aud_count > 0),
        .media_tokens = media_tokens,
        .framing_tokens = msg_count *| ESTIMATED_TOKENS_PER_MESSAGE_FRAME,
        .non_media_bytes = body.len -| media_data_bytes,
    };
}

const BoundedKeyResult = union(enum) {
    object_end,
    key: []const u8,
    too_long,
    invalid,
};

/// Reads the next object key into `buf`, draining any partial chunks of an
/// oversized (possibly escaped) key so the scanner is always left positioned
/// exactly at the key's value boundary.
fn readBoundedObjectKey(scanner: *std.json.Scanner, ba: std.mem.Allocator, buf: []u8) BoundedKeyResult {
    var len: usize = 0;
    var overflow = false;
    while (true) {
        const tok = scanner.next() catch return .invalid;
        switch (tok) {
            .object_end => return if (len == 0 and !overflow) .object_end else .invalid,
            .partial_string => |s| {
                if (len + s.len <= buf.len and !overflow) {
                    @memcpy(buf[len .. len + s.len], s);
                    len += s.len;
                } else {
                    overflow = true;
                }
            },
            .partial_string_escaped_1 => |b| {
                if (len + 1 <= buf.len and !overflow) {
                    @memcpy(buf[len .. len + 1], &b);
                    len += 1;
                } else overflow = true;
            },
            .partial_string_escaped_2 => |b| {
                if (len + 2 <= buf.len and !overflow) {
                    @memcpy(buf[len .. len + 2], &b);
                    len += 2;
                } else overflow = true;
            },
            .partial_string_escaped_3 => |b| {
                if (len + 3 <= buf.len and !overflow) {
                    @memcpy(buf[len .. len + 3], &b);
                    len += 3;
                } else overflow = true;
            },
            .partial_string_escaped_4 => |b| {
                if (len + 4 <= buf.len and !overflow) {
                    @memcpy(buf[len .. len + 4], &b);
                    len += 4;
                } else overflow = true;
            },
            .string => |s| {
                if (len + s.len <= buf.len and !overflow) {
                    @memcpy(buf[len .. len + s.len], s);
                    len += s.len;
                    return .{ .key = buf[0..len] };
                }
                return .too_long;
            },
            .allocated_string => |s| {
                defer ba.free(s);
                if (len + s.len <= buf.len and !overflow) {
                    @memcpy(buf[len .. len + s.len], s);
                    len += s.len;
                    return .{ .key = buf[0..len] };
                }
                return .too_long;
            },
            else => return .invalid,
        }
    }
}

/// Extracts the top-level `"model"` string from a JSON request body using a
/// bounded streaming scanner (zero DOM build). Returns `null` when absent or
/// non-string/empty; returns `error.ModelTooLong` if the `"model"` string
/// exceeds `max_model_len` bytes.
pub fn extractRequestedModelAlloc(allocator: std.mem.Allocator, body: []const u8) !?[]u8 {
    if (body.len == 0) return null;
    const max_model_len: usize = 512;
    var budget = BudgetAllocator{ .child = allocator, .limit = 64 * 1024 };
    const ba = budget.allocator();
    var scanner = std.json.Scanner.initCompleteInput(ba, body);
    defer scanner.deinit();

    const first = scanner.next() catch return null;
    if (first != .object_begin) return null;

    var found: ?[]u8 = null;
    errdefer if (found) |s| allocator.free(s);
    var key_buf: [256]u8 = undefined;

    while (true) {
        const key: []const u8 = switch (readBoundedObjectKey(&scanner, ba, &key_buf)) {
            .object_end => break,
            .too_long => {
                // Scanner is now positioned exactly at the oversized key's value.
                scanner.skipValue() catch return found;
                continue;
            },
            .invalid => return found,
            .key => |k| k,
        };

        if (std.mem.eql(u8, key, "model")) {
            const v = scanner.nextAllocMax(ba, .alloc_if_needed, max_model_len) catch |err| switch (err) {
                error.ValueTooLong => return error.ModelTooLong,
                else => return found,
            };
            defer if (v == .allocated_string) ba.free(v.allocated_string);
            const raw_val: ?[]const u8 = switch (v) {
                .string => |s| s,
                .allocated_string => |s| s,
                .object_begin, .array_begin => blk: {
                    scanner.skipValue() catch return found;
                    break :blk null;
                },
                else => null,
            };
            if (raw_val) |s| {
                if (found) |old| allocator.free(old);
                found = if (s.len > 0) try allocator.dupe(u8, s) else null;
            }
        } else {
            scanner.skipValue() catch return found;
        }
    }
    return found;
}

/// Extracts routing hints from an OpenAI or Anthropic JSON request body.
/// Uses the exact same `Wyhash(0, key)` hash as `openai_anthropic.zig:promptCacheKeyHash`.
pub fn extractPromptHints(allocator: std.mem.Allocator, body: []const u8) PromptHints {
    var hints = PromptHints{};
    if (body.len == 0) return hints;

    const parse_limit: usize = @min(@max(std.math.mul(usize, body.len, 4) catch MAX_HINT_PARSE_BYTES, 256 * 1024), MAX_HINT_PARSE_BYTES);
    const got_global = reserveGlobalDomBudget(parse_limit);
    defer if (got_global) {
        _ = global_hint_dom_bytes.fetchSub(@intCast(parse_limit), .release);
    };
    if (!got_global) {
        extractHintsStreamingFallback(allocator, body, &hints);
        const media = countMediaAndTextTokensRaw(body);
        if (media.requires_vision) hints.requires_vision = true;
        if (media.requires_audio) hints.requires_audio = true;
        const text_est: u64 = if (media.non_media_bytes > 0)
            @max(@as(u64, 1), media.non_media_bytes / 4)
        else
            0;
        hints.estimated_prompt_tokens = if (media.media_tokens > 0)
            text_est +| media.framing_tokens +| media.media_tokens
        else
            @max(@as(u64, 1), text_est) +| media.framing_tokens;
        return hints;
    }
    var budget = BudgetAllocator{ .child = allocator, .limit = parse_limit };
    var parsed = std.json.parseFromSlice(std.json.Value, budget.allocator(), body, .{}) catch {
        extractHintsStreamingFallback(allocator, body, &hints);
        const media = countMediaAndTextTokensRaw(body);
        if (media.requires_vision) hints.requires_vision = true;
        if (media.requires_audio) hints.requires_audio = true;
        // Sum non-media text estimate and media-token allowance while excluding
        // raw base64 media payloads from the byte-based text estimate.
        const text_est: u64 = if (media.non_media_bytes > 0)
            @max(@as(u64, 1), media.non_media_bytes / 4)
        else
            0;
        hints.estimated_prompt_tokens = if (media.media_tokens > 0)
            text_est +| media.framing_tokens +| media.media_tokens
        else
            @max(@as(u64, 1), text_est) +| media.framing_tokens;
        return hints;
    };
    defer parsed.deinit();
    if (parsed.value != .object) return hints;
    const root = parsed.value.object;

    if (root.get("stream")) |sv| {
        if (sv == .bool) hints.stream = sv.bool;
    }

    if (root.get("prompt_cache_key")) |kv| {
        if (kv == .string and kv.string.len > 0) {
            hints.prompt_cache_key_hash = std.hash.Wyhash.hash(0, kv.string);
        }
    }

    // Match `openai_anthropic.zig`: if `max_output_tokens` is present (even null),
    // do not fall through to legacy `max_tokens` / `max_completion_tokens`.
    const max_tok_val: ?std.json.Value = if (root.get("max_output_tokens")) |mt0|
        (if (mt0 != .null) mt0 else null)
    else blk: {
        if (root.get("max_tokens")) |mt1| {
            if (mt1 != .null) break :blk mt1;
        }
        if (root.get("max_completion_tokens")) |mt2| {
            if (mt2 != .null) break :blk mt2;
        }
        break :blk null;
    };
    if (max_tok_val) |mv| {
        switch (mv) {
            .integer => |i| {
                if (i > 0) {
                    hints.max_output_tokens = @intCast(i);
                    hints.max_output_tokens_explicit = true;
                }
            },
            .number_string => |s| {
                if (std.fmt.parseInt(u64, s, 10)) |v| {
                    if (v > 0) {
                        hints.max_output_tokens = v;
                        hints.max_output_tokens_explicit = true;
                    }
                } else |_| {}
            },
            else => {},
        }
    }

    var text_bytes: u64 = 0;
    var media_tokens: u64 = 0;
    var framing_tokens: u64 = 0;
    var hasher = std.hash.Wyhash.init(0);
    var saw_prefix_content = false;

    if (root.get("system")) |sys| {
        saw_prefix_content = true;
        hasher.update("sys:");
        updatePrefixHashAndBytes(sys, &hasher, &text_bytes, &hints.requires_vision, &hints.requires_audio, &media_tokens);
    }
    if (root.get("instructions")) |inst| {
        saw_prefix_content = true;
        hasher.update("inst:");
        updatePrefixHashAndBytes(inst, &hasher, &text_bytes, &hints.requires_vision, &hints.requires_audio, &media_tokens);
    }
    if (root.get("tools")) |tools| {
        text_bytes +|= jsonValueByteLen(tools);
    }
    if (root.get("functions")) |funcs| {
        text_bytes +|= jsonValueByteLen(funcs);
    }
    if (root.get("response_format")) |rf| {
        text_bytes +|= jsonValueByteLen(rf);
    }
    if (root.get("text")) |txt| {
        if (txt == .object) {
            if (txt.object.get("format")) |fmt| {
                text_bytes +|= jsonValueByteLen(fmt);
            }
        }
    }
    if (root.get("messages")) |msgs| {
        if (msgs == .array and msgs.array.items.len > 0) {
            saw_prefix_content = true;
            framing_tokens +|= @as(u64, msgs.array.items.len) *| ESTIMATED_TOKENS_PER_MESSAGE_FRAME;
            // Hash first message for stable multi-turn prefix affinity while
            // estimating tokens across all messages.
            hasher.update("msg0:");
            updatePrefixHashAndBytes(msgs.array.items[0], &hasher, &text_bytes, &hints.requires_vision, &hints.requires_audio, &media_tokens);
            var dummy_hasher = std.hash.Wyhash.init(0);
            for (msgs.array.items[1..]) |m| {
                updatePrefixHashAndBytes(m, &dummy_hasher, &text_bytes, &hints.requires_vision, &hints.requires_audio, &media_tokens);
            }
        }
    }
    if (root.get("prompt")) |pr| {
        saw_prefix_content = true;
        hasher.update("prm:");
        updatePrefixHashAndBytes(pr, &hasher, &text_bytes, &hints.requires_vision, &hints.requires_audio, &media_tokens);
    }
    if (root.get("input")) |inp| {
        saw_prefix_content = true;
        if (inp == .array) {
            framing_tokens +|= @as(u64, inp.array.items.len) *| ESTIMATED_TOKENS_PER_MESSAGE_FRAME;
        }
        hasher.update("inp:");
        updatePrefixHashAndBytes(inp, &hasher, &text_bytes, &hints.requires_vision, &hints.requires_audio, &media_tokens);
    }

    if (saw_prefix_content) {
        hints.prefix_hash = hasher.final();
    }

    if (root.get("prompt_token_ids")) |tids| {
        if (tids == .array and tids.array.items.len > 0) {
            hints.estimated_prompt_tokens = tids.array.items.len;
            return hints;
        }
    }

    const base_tokens: u64 = if (text_bytes > 0)
        @max(@as(u64, 1), (text_bytes + 3) / 4)
    else if (media_tokens > 0)
        0
    else
        @max(@as(u64, 1), (body.len + 3) / 4);
    hints.estimated_prompt_tokens = base_tokens +| framing_tokens +| media_tokens;
    return hints;
}

/// Parses up to 32 hex chars into a 16-byte fingerprint/salt (zero-padded if shorter).
pub fn parseHex16(hex: []const u8) ?[16]u8 {
    var out: [16]u8 = @splat(0);
    if (hex.len == 0 or hex.len > 32 or (hex.len % 2) != 0) return null;
    const n_bytes = hex.len / 2;
    for (0..n_bytes) |i| {
        out[i] = std.fmt.parseInt(u8, hex[i * 2 .. i * 2 + 2], 16) catch return null;
    }
    return out;
}

/// Removes top-level `"prompt_cache_key"` from a JSON object body using a
/// bounded streaming `std.json.Scanner` (zero DOM amplification, preserves all
/// unrelated numbers and whitespace verbatim, and handles `\uXXXX` escapes).
/// Returns `null` when the key is absent or the body is not a JSON object.
pub fn stripPromptCacheKeyAlloc(allocator: std.mem.Allocator, body: []const u8) !?[]u8 {
    if (body.len == 0) return null;
    var budget = BudgetAllocator{ .child = allocator, .limit = 256 * 1024 };
    const ba = budget.allocator();
    var scanner = std.json.Scanner.initCompleteInput(ba, body);
    defer scanner.deinit();

    const first_tok = scanner.next() catch return null;
    if (first_tok != .object_begin) return null;

    var aw = std.Io.Writer.Allocating.init(allocator);
    var returned = false;
    defer if (!returned) aw.deinit();
    try aw.writer.writeByte('{');

    var prev_end: usize = scanner.cursor;
    var wrote_any = false;
    var removed = false;

    while (true) {
        const key_start = std.mem.indexOfScalarPos(u8, body, prev_end, '"');
        const key_tok = scanner.nextAllocMax(ba, .alloc_if_needed, 256) catch |err| switch (err) {
            error.ValueTooLong => {
                // Key is too long to decode to "prompt_cache_key"; keep verbatim.
                const ks = key_start orelse return null;
                scanner.skipValue() catch return null;
                const val_end = scanner.cursor;
                if (wrote_any) try aw.writer.writeByte(',');
                wrote_any = true;
                try aw.writer.writeAll(body[ks..val_end]);
                prev_end = val_end;
                continue;
            },
            else => return null,
        };
        defer if (key_tok == .allocated_string) ba.free(key_tok.allocated_string);
        const key_str: []const u8 = switch (key_tok) {
            .object_end => break,
            .string => |s| s,
            .allocated_string => |s| s,
            else => return null,
        };
        const ks = key_start orelse return null;
        scanner.skipValue() catch return null;
        const val_end = scanner.cursor;
        if (std.mem.eql(u8, key_str, "prompt_cache_key")) {
            removed = true;
        } else {
            if (wrote_any) try aw.writer.writeByte(',');
            wrote_any = true;
            try aw.writer.writeAll(body[ks..val_end]);
        }
        prev_end = val_end;
    }

    if (!removed) return null;
    try aw.writer.writeByte('}');
    const out = try aw.toOwnedSlice();
    returned = true;
    return out;
}

/// Returns true only for loopback hostnames/addresses where plaintext HTTP
/// credential forwarding does not leave the local host.
pub fn isLoopbackHost(host: []const u8) bool {
    const trimmed = if (std.mem.startsWith(u8, host, "[") and std.mem.endsWith(u8, host, "]"))
        host[1 .. host.len - 1]
    else
        host;
    if (std.ascii.eqlIgnoreCase(trimmed, "localhost")) return true;
    if (std.mem.eql(u8, trimmed, "::1") or std.mem.eql(u8, trimmed, "0:0:0:0:0:0:0:1")) return true;
    if (std.Io.net.IpAddress.parse(trimmed, 80)) |addr| {
        const loopback_v6 = [16]u8{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 };
        return switch (addr) {
            .ip4 => |ip4| ip4.bytes[0] == 127,
            .ip6 => |ip6| std.mem.eql(u8, &ip6.bytes, &loopback_v6),
        };
    } else |_| {}
    return false;
}

/// Returns true when the raw HTTP request carries a non-`identity` `Content-Encoding`
/// header (e.g. `gzip` or `zstd`), so compressed bodies are proxied verbatim to decode
/// instead of embedded into the PD control JSON envelope.
pub fn hasNonIdentityContentEncoding(raw_request: []const u8) bool {
    const head_end = findHeaderEnd(raw_request) orelse return false;
    var lines = std.mem.splitSequence(u8, raw_request[0 .. head_end - 4], "\r\n");
    _ = lines.next();
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const name = std.mem.trim(u8, line[0..colon], " \t");
        if (!std.ascii.eqlIgnoreCase(name, "content-encoding")) continue;
        const val = std.mem.trim(u8, line[colon + 1 ..], " \t");
        if (val.len > 0 and !std.ascii.eqlIgnoreCase(val, "identity")) return true;
    }
    return false;
}

/// Returns true when the raw HTTP request header block carries auth credentials.
pub fn hasCredentialHeader(raw_request: []const u8) bool {
    const head_end = findHeaderEnd(raw_request) orelse return false;
    var lines = std.mem.splitSequence(u8, raw_request[0 .. head_end - 4], "\r\n");
    _ = lines.next();
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const name = std.mem.trim(u8, line[0..colon], " \t");
        if (std.ascii.eqlIgnoreCase(name, "authorization") or
            std.ascii.eqlIgnoreCase(name, "proxy-authorization") or
            std.ascii.eqlIgnoreCase(name, "x-api-key") or
            std.ascii.eqlIgnoreCase(name, "api-key") or
            std.ascii.eqlIgnoreCase(name, "x-auth-token") or
            std.ascii.eqlIgnoreCase(name, "x-access-token") or
            std.ascii.eqlIgnoreCase(name, "cookie"))
        {
            return true;
        }
    }
    return false;
}

pub const MAX_CONNECTION_OPTIONS: usize = 64;

/// Writes end-to-end request headers from `raw_request` to `w`, skipping
/// hop-by-hop, Connection-nominated, and router-managed headers.
/// Returns `error.TooManyConnectionOptions` if more than `MAX_CONNECTION_OPTIONS`
/// custom `Connection:` tokens appear, keeping forwarding strictly O(H).
pub fn writeForwardedRequestHeaders(w: *std.Io.Writer, raw_request: []const u8, skip_content_type: bool, skip_content_encoding: bool) !void {
    const head_end = findHeaderEnd(raw_request) orelse return;
    const header_block = raw_request[0 .. head_end - 4];

    var conn_opts: [MAX_CONNECTION_OPTIONS][]const u8 = undefined;
    var conn_opt_count: usize = 0;
    {
        var scan = std.mem.splitSequence(u8, header_block, "\r\n");
        _ = scan.next();
        while (scan.next()) |line| {
            const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
            const hname = std.mem.trim(u8, line[0..colon], " \t");
            if (!std.ascii.eqlIgnoreCase(hname, "connection")) continue;
            var tokens = std.mem.splitScalar(u8, line[colon + 1 ..], ',');
            while (tokens.next()) |tok| {
                const trimmed = std.mem.trim(u8, tok, " \t");
                if (trimmed.len == 0 or
                    std.ascii.eqlIgnoreCase(trimmed, "close") or
                    std.ascii.eqlIgnoreCase(trimmed, "keep-alive"))
                {
                    continue;
                }
                if (conn_opt_count >= conn_opts.len) return error.TooManyConnectionOptions;
                conn_opts[conn_opt_count] = trimmed;
                conn_opt_count += 1;
            }
        }
    }

    var lines = std.mem.splitSequence(u8, header_block, "\r\n");
    _ = lines.next();
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const name = std.mem.trim(u8, line[0..colon], " \t");
        const val = std.mem.trim(u8, line[colon + 1 ..], " \t");
        if (name.len == 0) continue;
        if (std.ascii.eqlIgnoreCase(name, "host") or
            std.ascii.eqlIgnoreCase(name, "content-length") or
            std.ascii.eqlIgnoreCase(name, "transfer-encoding") or
            std.ascii.eqlIgnoreCase(name, "connection") or
            std.ascii.eqlIgnoreCase(name, "keep-alive") or
            std.ascii.eqlIgnoreCase(name, "proxy-authenticate") or
            std.ascii.eqlIgnoreCase(name, "proxy-authorization") or
            std.ascii.eqlIgnoreCase(name, "te") or
            std.ascii.eqlIgnoreCase(name, "trailer") or
            std.ascii.eqlIgnoreCase(name, "upgrade") or
            std.ascii.eqlIgnoreCase(name, "expect") or
            std.ascii.eqlIgnoreCase(name, "x-hix2-pd-session") or
            std.ascii.eqlIgnoreCase(name, "x-hix2-pd-prefill-worker") or
            (skip_content_type and std.ascii.eqlIgnoreCase(name, "content-type")) or
            (skip_content_encoding and std.ascii.eqlIgnoreCase(name, "content-encoding")))
        {
            continue;
        }
        var nominated = false;
        for (conn_opts[0..conn_opt_count]) |opt| {
            if (std.ascii.eqlIgnoreCase(opt, name)) {
                nominated = true;
                break;
            }
        }
        if (nominated) continue;
        try w.print("{s}: {s}\r\n", .{ name, val });
    }
}

/// Formats a host/port pair suitable for HTTP `Host:` headers and `host:port`
/// addresses, bracketing IPv6 literals (e.g. `"::1", 8001` -> `"[::1]:8001"`).
pub fn formatHostPortAlloc(allocator: std.mem.Allocator, host: []const u8, port: u16) ![]u8 {
    if (std.mem.indexOfScalar(u8, host, ':') != null and !std.mem.startsWith(u8, host, "[")) {
        return try std.fmt.allocPrint(allocator, "[{s}]:{d}", .{ host, port });
    }
    return try std.fmt.allocPrint(allocator, "{s}:{d}", .{ host, port });
}

/// Standard wildcard CORS headers matching `src/server/io_uring_http.zig`.
/// Bearer/API-key headers are permitted across origins; ambient cookie-based
/// cross-origin credentials are intentionally disallowed (never reflect an
/// arbitrary `Origin` with `Access-Control-Allow-Credentials: true`).
/// `hasCredentialHeader` separately guards `Cookie` on plaintext non-loopback workers.
pub const CORS_HEADERS =
    "Access-Control-Allow-Origin: *\r\n" ++
    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" ++
    "Access-Control-Allow-Headers: authorization, content-type, content-encoding, x-request-id, x-session-id, anthropic-version, anthropic-beta, x-api-key, api-key, x-auth-token, x-access-token\r\n" ++
    "Access-Control-Expose-Headers: Stencil-Cost-Usd, X-Request-Id\r\n";

pub fn buildJsonErrorResponse(
    allocator: std.mem.Allocator,
    status_line: []const u8,
    err_type: []const u8,
    message: []const u8,
) ![]u8 {
    const body = try std.fmt.allocPrint(
        allocator,
        "{{\"error\":{{\"type\":\"{s}\",\"message\":\"{s}\"}}}}",
        .{ err_type, message },
    );
    defer allocator.free(body);
    return try std.fmt.allocPrint(
        allocator,
        "HTTP/1.1 {s}\r\n{s}Content-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ status_line, CORS_HEADERS, body.len, body },
    );
}

pub fn buildJsonOkResponse(allocator: std.mem.Allocator, body: []const u8) ![]u8 {
    return try std.fmt.allocPrint(
        allocator,
        "HTTP/1.1 200 OK\r\n{s}Content-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ CORS_HEADERS, body.len, body },
    );
}

// ===========================================================================
// Tests
// ===========================================================================

test "parseWorkerSpec validates roles and HTTP URLs" {
    const s1 = try parseWorkerSpec("prefill=http://127.0.0.1:8001");
    try std.testing.expectEqual(pd_registry.WorkerRole.prefill, s1.role);
    try std.testing.expectEqualStrings("127.0.0.1", s1.host);
    try std.testing.expectEqual(@as(u16, 8001), s1.port);
    try std.testing.expectEqualStrings("http://127.0.0.1:8001", s1.base_url);

    const s2 = try parseWorkerSpec("decode=http://10.0.0.5:9000/");
    try std.testing.expectEqual(pd_registry.WorkerRole.decode, s2.role);
    try std.testing.expectEqualStrings("http://10.0.0.5:9000", s2.base_url);

    const s3 = try parseWorkerSpec("both=http://[::1]:8080");
    try std.testing.expectEqual(pd_registry.WorkerRole.both, s3.role);
    try std.testing.expectEqualStrings("::1", s3.host);
    try std.testing.expectEqual(@as(u16, 8080), s3.port);

    try std.testing.expectError(error.InvalidWorkerSpec, parseWorkerSpec("http://127.0.0.1:8001"));
    try std.testing.expectError(error.InvalidRole, parseWorkerSpec("gpu=http://127.0.0.1:8001"));
    try std.testing.expectError(error.InvalidUrl, parseWorkerSpec("both=https://127.0.0.1:8001"));
    try std.testing.expectError(error.InvalidPort, parseWorkerSpec("both=http://127.0.0.1:0"));
}

test "parseRequestHeaders, parseResponseHeaders, and tryDecodeChunked" {
    const req = "POST /v1/chat/completions?x=1 HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
    const pr = (try parseRequestHeaders(req)).?;
    try std.testing.expectEqualStrings("POST", pr.method);
    try std.testing.expectEqualStrings("/v1/chat/completions", pr.path);
    try std.testing.expectEqual(@as(?usize, 2), pr.content_length);
    try std.testing.expect(!pr.keep_alive);

    const resp = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nTransfer-Encoding: chunked\r\n\r\n";
    const presp = (try parseResponseHeaders(resp)).?;
    try std.testing.expectEqual(@as(u16, 200), presp.status_code);
    try std.testing.expect(presp.is_sse);
    try std.testing.expect(presp.chunked);

    const decoded = (try tryDecodeChunked(std.testing.allocator, "5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n")).?;
    defer std.testing.allocator.free(decoded);
    try std.testing.expectEqualStrings("hello world", decoded);
    try std.testing.expect((try tryDecodeChunked(std.testing.allocator, "5\r\nhel")) == null);
    try std.testing.expectError(error.InvalidChunkedEncoding, tryDecodeChunked(std.testing.allocator, "ffffffffffffffff\r\nabc\r\n"));

    const stream = "5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
    var inc = ChunkedDecoder{};
    defer inc.deinit(std.testing.allocator);
    var end: usize = 1;
    while (end < stream.len) : (end += 1) {
        try std.testing.expect(!(try inc.advance(std.testing.allocator, stream[0..end])));
    }
    try std.testing.expect(try inc.advance(std.testing.allocator, stream));
    const inc_decoded = try inc.toOwnedSlice(std.testing.allocator);
    defer std.testing.allocator.free(inc_decoded);
    try std.testing.expectEqualStrings("hello world", inc_decoded);

    // Oversized chunk-size line is rejected without unbounded scanning.
    var bad_line_buf: [MAX_CHUNK_LINE_BYTES + 8]u8 = @splat('0');
    var bad_dec = ChunkedDecoder{};
    defer bad_dec.deinit(std.testing.allocator);
    try std.testing.expectError(error.InvalidChunkedEncoding, bad_dec.advance(std.testing.allocator, &bad_line_buf));

    const h4 = try formatHostPortAlloc(std.testing.allocator, "127.0.0.1", 8001);
    defer std.testing.allocator.free(h4);
    try std.testing.expectEqualStrings("127.0.0.1:8001", h4);
    const h6 = try formatHostPortAlloc(std.testing.allocator, "::1", 8001);
    defer std.testing.allocator.free(h6);
    try std.testing.expectEqualStrings("[::1]:8001", h6);
}

test "extractPromptHints parses cache key, stream, vision, and token estimate" {
    const alloc = std.testing.allocator;
    const body =
        \\{"model":"qwen4","stream":true,"prompt_cache_key":"sess-42","messages":[{"role":"system","content":"sys prompt"},{"role":"user","content":[{"type":"text","text":"look"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}]}
    ;
    const h = extractPromptHints(alloc, body);
    try std.testing.expect(h.stream);
    try std.testing.expect(h.requires_vision);
    try std.testing.expectEqual(std.hash.Wyhash.hash(0, "sess-42"), h.prompt_cache_key_hash.?);
    try std.testing.expect(h.prefix_hash != null);
    try std.testing.expect(h.estimated_prompt_tokens >= ESTIMATED_TOKENS_PER_IMAGE + 4);
    try std.testing.expect(h.estimated_prompt_tokens < 2 * ESTIMATED_TOKENS_PER_IMAGE);

    const two_img = extractPromptHints(
        alloc,
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"compare\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"https://a.example/1.png\"}},{\"type\":\"image_url\",\"image_url\":{\"url\":\"https://a.example/2.png\"}}]}]}",
    );
    try std.testing.expect(two_img.requires_vision);
    try std.testing.expect(two_img.estimated_prompt_tokens >= 2 * ESTIMATED_TOKENS_PER_IMAGE);

    const hi_mp = extractPromptHints(
        alloc,
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"https://a.example/big.png\",\"max_pixels\":16777216}}]}]}",
    );
    try std.testing.expect(hi_mp.requires_vision);
    try std.testing.expectEqual(@as(u64, 16_384) + ESTIMATED_TOKENS_PER_MESSAGE_FRAME, hi_mp.estimated_prompt_tokens);

    const hi_dim = extractPromptHints(
        alloc,
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"https://a.example/big.png\",\"width\":4096,\"height\":4096}}]}]}",
    );
    try std.testing.expectEqual(@as(u64, 16_384) + ESTIMATED_TOKENS_PER_MESSAGE_FRAME, hi_dim.estimated_prompt_tokens);

    const hi_detail = extractPromptHints(
        alloc,
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"https://a.example/big.png\",\"detail\":\"high\"}}]}]}",
    );
    try std.testing.expectEqual(ESTIMATED_TOKENS_PER_HIGH_RES_IMAGE + ESTIMATED_TOKENS_PER_MESSAGE_FRAME, hi_detail.estimated_prompt_tokens);

    const lo_detail = extractPromptHints(
        alloc,
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"https://a.example/sm.png\",\"detail\":\"low\"}}]}]}",
    );
    try std.testing.expectEqual(ESTIMATED_TOKENS_PER_IMAGE + ESTIMATED_TOKENS_PER_MESSAGE_FRAME, lo_detail.estimated_prompt_tokens);

    const video_req = extractPromptHints(
        alloc,
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"describe\"},{\"type\":\"video_url\",\"video_url\":{\"url\":\"https://a.example/clip.mp4\"}}]}]}",
    );
    try std.testing.expect(video_req.requires_vision);
    try std.testing.expect(video_req.estimated_prompt_tokens >= ESTIMATED_TOKENS_PER_VIDEO);
    try std.testing.expect(video_req.estimated_prompt_tokens < 2 * ESTIMATED_TOKENS_PER_VIDEO);

    const video_key_req = extractPromptHints(
        alloc,
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"video\":\"data:video/mp4;base64,AA==\"}]}]}",
    );
    try std.testing.expect(video_key_req.requires_vision);
    try std.testing.expect(video_key_req.estimated_prompt_tokens >= ESTIMATED_TOKENS_PER_VIDEO);

    const video_frames_req = extractPromptHints(
        alloc,
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"video_url\",\"video_url\":{\"frames\":[\"data:image/png;base64,AA==\",\"data:image/png;base64,AA==\",\"data:image/png;base64,AA==\",\"data:image/png;base64,AA==\",\"data:image/png;base64,AA==\",\"data:image/png;base64,AA==\"]}}]}]}",
    );
    try std.testing.expect(video_frames_req.requires_vision);
    try std.testing.expect(video_frames_req.estimated_prompt_tokens >= 6 * ESTIMATED_TOKENS_PER_IMAGE);

    // Audio-only payload with large base64 data estimates audio tokens, not raw body bytes.
    const b64_audio = try alloc.alloc(u8, 20_000);
    defer alloc.free(b64_audio);
    @memset(b64_audio, 'A');
    const audio_json = try std.fmt.allocPrint(
        alloc,
        "{{\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"input_audio\",\"input_audio\":{{\"data\":\"{s}\",\"format\":\"wav\"}}}}]}}]}}",
        .{b64_audio},
    );
    defer alloc.free(audio_json);
    const audio_only = extractPromptHints(alloc, audio_json);
    try std.testing.expect(!audio_only.requires_vision);
    try std.testing.expect(audio_only.requires_audio);
    try std.testing.expectEqual(ESTIMATED_TOKENS_PER_AUDIO + ESTIMATED_TOKENS_PER_MESSAGE_FRAME, audio_only.estimated_prompt_tokens);

    // Explicit duration scales audio tokens conservatively (13 tok/s).
    const audio_dur = extractPromptHints(
        alloc,
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"input_audio\",\"input_audio\":{\"data\":\"AAAA\",\"format\":\"wav\",\"duration\":120}}]}]}",
    );
    try std.testing.expect(audio_dur.requires_audio);
    try std.testing.expectEqual(@as(u64, 1_560) + ESTIMATED_TOKENS_PER_MESSAGE_FRAME, audio_dur.estimated_prompt_tokens);

    // Real 10s 16kHz mono 16-bit WAV RIFF header estimates 130 tokens from header metadata.
    var wav_hdr: [48]u8 = @splat(0);
    @memcpy(wav_hdr[0..4], "RIFF");
    std.mem.writeInt(u32, wav_hdr[4..8], 320_036, .little);
    @memcpy(wav_hdr[8..12], "WAVE");
    @memcpy(wav_hdr[12..16], "fmt ");
    std.mem.writeInt(u32, wav_hdr[16..20], 16, .little);
    std.mem.writeInt(u16, wav_hdr[20..22], 1, .little); // PCM
    std.mem.writeInt(u16, wav_hdr[22..24], 1, .little); // mono
    std.mem.writeInt(u32, wav_hdr[24..28], 16_000, .little); // sample rate
    std.mem.writeInt(u32, wav_hdr[28..32], 32_000, .little); // byte rate
    std.mem.writeInt(u16, wav_hdr[32..34], 2, .little); // block align
    std.mem.writeInt(u16, wav_hdr[34..36], 16, .little); // bits per sample
    @memcpy(wav_hdr[36..40], "data");
    std.mem.writeInt(u32, wav_hdr[40..44], 320_000, .little); // 10s payload
    var wav_b64: [64]u8 = undefined;
    const encoded = std.base64.standard.Encoder.encode(&wav_b64, &wav_hdr);
    const wav_json = try std.fmt.allocPrint(
        alloc,
        "{{\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"input_audio\",\"input_audio\":{{\"data\":\"{s}\",\"format\":\"wav\"}}}}]}}]}}",
        .{encoded},
    );
    defer alloc.free(wav_json);
    const audio_wav = extractPromptHints(alloc, wav_json);
    try std.testing.expect(audio_wav.requires_audio);
    try std.testing.expectEqual(@as(u64, 130) + ESTIMATED_TOKENS_PER_MESSAGE_FRAME, audio_wav.estimated_prompt_tokens);

    // Raw fallback sets `requires_audio`.
    const raw_aud = countMediaAndTextTokensRaw(wav_json);
    try std.testing.expect(raw_aud.requires_audio);

    // Many short messages include per-message framing allowance in both DOM and raw fallback.
    var many_aw = std.Io.Writer.Allocating.init(alloc);
    defer many_aw.deinit();
    try many_aw.writer.writeAll("{\"messages\":[");
    for (0..100) |mi| {
        if (mi > 0) try many_aw.writer.writeByte(',');
        try many_aw.writer.writeAll("{\"role\":\"user\",\"content\":\"a\"}");
    }
    try many_aw.writer.writeAll("]}");
    const many_dom = extractPromptHints(alloc, many_aw.written());
    try std.testing.expect(many_dom.estimated_prompt_tokens >= 100 * ESTIMATED_TOKENS_PER_MESSAGE_FRAME);
    const many_raw = countMediaAndTextTokensRaw(many_aw.written());
    try std.testing.expectEqual(@as(u64, 100) * ESTIMATED_TOKENS_PER_MESSAGE_FRAME, many_raw.framing_tokens);

    // Oversized escaped key (>256 bytes) must not desync `extractRequestedModelAlloc`.
    var esc_aw = std.Io.Writer.Allocating.init(alloc);
    defer esc_aw.deinit();
    try esc_aw.writer.writeAll("{\"");
    for (0..300) |_| try esc_aw.writer.writeAll("\\u0061");
    try esc_aw.writer.writeAll("\":{\"nested\":1},\"model\":\"wrong-model\"}");
    const esc_model = (try extractRequestedModelAlloc(alloc, esc_aw.written())).?;
    defer alloc.free(esc_model);
    try std.testing.expectEqualStrings("wrong-model", esc_model);

    // Bare CR/LF control characters in request target or header values must be rejected.
    try std.testing.expectError(error.InvalidHttpRequest, parseRequestHeaders("POST /v1/chat\nX-Injected:1 HTTP/1.1\r\nHost: x\r\n\r\n"));
    try std.testing.expectError(error.InvalidHttpRequest, parseRequestHeaders("POST /v1/chat HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\rX-Bad: 1\r\n\r\n"));

    const ok_resp = try buildJsonOkResponse(alloc, "{\"status\":\"ok\"}");
    defer alloc.free(ok_resp);
    try std.testing.expect(std.mem.indexOf(u8, ok_resp, "Access-Control-Allow-Origin: *\r\n") != null);
    const err_resp = try buildJsonErrorResponse(alloc, "503 Service Unavailable", "server_busy", "busy");
    defer alloc.free(err_resp);
    try std.testing.expect(std.mem.indexOf(u8, err_resp, "Access-Control-Allow-Origin: *\r\n") != null);

    const tok_body = "{\"prompt_token_ids\":[1,2,3,4,5,6,7,8],\"max_output_tokens\":2048}";
    const h2 = extractPromptHints(alloc, tok_body);
    try std.testing.expectEqual(@as(u64, 8), h2.estimated_prompt_tokens);
    try std.testing.expectEqual(@as(u64, 2048), h2.max_output_tokens);
    try std.testing.expectEqual(DEFAULT_MAX_OUTPUT_TOKENS, h.max_output_tokens);

    const h3 = extractPromptHints(alloc, "{\"max_completion_tokens\":512}");
    try std.testing.expectEqual(@as(u64, 512), h3.max_output_tokens);
    try std.testing.expect(h3.max_output_tokens_explicit);
    try std.testing.expect(!h.max_output_tokens_explicit);
    const h4 = extractPromptHints(alloc, "{\"max_tokens\":256}");
    try std.testing.expectEqual(@as(u64, 256), h4.max_output_tokens);
    const h_null_fallback = extractPromptHints(alloc, "{\"max_completion_tokens\":null,\"max_tokens\":64}");
    try std.testing.expectEqual(@as(u64, 64), h_null_fallback.max_output_tokens);
    const h_prec = extractPromptHints(alloc, "{\"max_tokens\":128,\"max_completion_tokens\":512}");
    try std.testing.expectEqual(@as(u64, 128), h_prec.max_output_tokens);
    const h_zero = extractPromptHints(alloc, "{\"max_tokens\":0}");
    try std.testing.expect(!h_zero.max_output_tokens_explicit);
    const h_neg = extractPromptHints(alloc, "{\"max_completion_tokens\":-5}");
    try std.testing.expect(!h_neg.max_output_tokens_explicit);
    const h_out_null = extractPromptHints(alloc, "{\"max_output_tokens\":null,\"max_tokens\":64}");
    try std.testing.expect(!h_out_null.max_output_tokens_explicit);
    var fb_out_null = PromptHints{};
    extractHintsStreamingFallback(alloc, "{\"max_output_tokens\":null,\"max_tokens\":64}", &fb_out_null);
    try std.testing.expect(!fb_out_null.max_output_tokens_explicit);
    try std.testing.expect(hasNonIdentityContentEncoding("POST /v1/chat/completions HTTP/1.1\r\nContent-Encoding: gzip\r\n\r\n"));
    try std.testing.expect(!hasNonIdentityContentEncoding("POST /v1/chat/completions HTTP/1.1\r\nContent-Encoding: identity\r\n\r\n"));
    try std.testing.expect(!hasNonIdentityContentEncoding("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n\r\n"));

    const no_tools = extractPromptHints(alloc, "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
    const with_tools = extractPromptHints(
        alloc,
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"search\",\"description\":\"Search documents across the corpus\",\"parameters\":{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\"}}}}}],\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"out\",\"schema\":{\"type\":\"object\"}}}}",
    );
    try std.testing.expect(with_tools.estimated_prompt_tokens > no_tools.estimated_prompt_tokens + 40);
    const no_text_fmt = extractPromptHints(alloc, "{\"input\":\"hi\"}");
    const with_text_fmt = extractPromptHints(
        alloc,
        "{\"input\":\"hi\",\"text\":{\"format\":{\"type\":\"json_schema\",\"name\":\"out\",\"schema\":{\"type\":\"object\",\"properties\":{\"answer\":{\"type\":\"string\"}}}}}}",
    );
    try std.testing.expect(with_text_fmt.estimated_prompt_tokens > no_text_fmt.estimated_prompt_tokens + 20);

    const with_tool_history = extractPromptHints(
        alloc,
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":\"\",\"reasoning_content\":\"thinking through multiple hypotheses carefully before calling tools\",\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"/very/long/path/to/some/module/file.zig\\\",\\\"start_line\\\":1,\\\"end_line\\\":200}\"}}]}]}",
    );
    try std.testing.expect(with_tool_history.estimated_prompt_tokens > no_tools.estimated_prompt_tokens + 40);

    const with_resp_tool = extractPromptHints(
        alloc,
        "{\"input\":[{\"type\":\"message\",\"content\":\"hi\"},{\"type\":\"function_call\",\"name\":\"search\",\"arguments\":\"{\\\"query\\\":\\\"distributed prefill decode disaggregation\\\"}\"},{\"type\":\"function_call_output\",\"output\":\"result payload with many detailed tokens for routing estimation\"}]}",
    );
    try std.testing.expect(with_resp_tool.estimated_prompt_tokens > no_tools.estimated_prompt_tokens + 25);

    const stripped = (try stripPromptCacheKeyAlloc(alloc, "{\"model\":\"q\",\"prompt_cache_key\":\"sess-1\",\"messages\":[]}")).?;
    defer alloc.free(stripped);
    try std.testing.expect(std.mem.indexOf(u8, stripped, "prompt_cache_key") == null);
    try std.testing.expect(std.mem.indexOf(u8, stripped, "\"model\":\"q\"") != null);
    try std.testing.expect((try stripPromptCacheKeyAlloc(alloc, "{\"model\":\"q\"}")) == null);

    // Unicode-escaped key name + high-precision decimal preserved verbatim.
    const stripped_esc = (try stripPromptCacheKeyAlloc(alloc, "{\"model\":\"q\",\"\\u0070rompt_cache_key\":\"sess-2\",\"temp\":0.123456789012345678901}")).?;
    defer alloc.free(stripped_esc);
    try std.testing.expect(std.mem.indexOf(u8, stripped_esc, "sess-2") == null);
    try std.testing.expect(std.mem.indexOf(u8, stripped_esc, "0.123456789012345678901") != null);

    // Plaintext non-loopback credential guard helpers.
    try std.testing.expect(isLoopbackHost("127.0.0.1"));
    try std.testing.expect(isLoopbackHost("localhost"));
    try std.testing.expect(isLoopbackHost("::1"));
    try std.testing.expect(!isLoopbackHost("10.0.0.5"));
    try std.testing.expect(!isLoopbackHost("worker.internal"));
    try std.testing.expect(hasCredentialHeader("POST /v1/models HTTP/1.1\r\nAuthorization: Bearer x\r\n\r\n"));
    try std.testing.expect(hasCredentialHeader("POST /v1/models HTTP/1.1\r\nx-api-key: k\r\n\r\n"));
    try std.testing.expect(hasCredentialHeader("POST /v1/models HTTP/1.1\r\nCookie: sid=abc\r\n\r\n"));
    try std.testing.expect(hasCredentialHeader("POST /v1/models HTTP/1.1\r\nx-auth-token: t\r\n\r\n"));
    try std.testing.expect(hasCredentialHeader("POST /v1/models HTTP/1.1\r\napi-key: k\r\n\r\n"));
    try std.testing.expect(!hasCredentialHeader("GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n"));

    const exp_req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\nContent-Length: 2\r\n\r\n{}";
    const exp_pr = (try parseRequestHeaders(exp_req)).?;
    try std.testing.expect(exp_pr.expect_continue);

    const fwd_req =
        "POST /v1/messages HTTP/1.1\r\n" ++
        "Host: router:8000\r\n" ++
        "Connection: keep-alive, X-Hop-Custom\r\n" ++
        "X-Hop-Custom: drop-me\r\n" ++
        "Transfer-Encoding: chunked\r\n" ++
        "Expect: 100-continue\r\n" ++
        "Content-Type: application/json\r\n" ++
        "Content-Length: 2\r\n" ++
        "Authorization: Bearer tok-123\r\n" ++
        "x-api-key: sk-ant\r\n" ++
        "anthropic-version: 2023-06-01\r\n" ++
        "Content-Encoding: gzip\r\n" ++
        "X-Hix2-Pd-Session: spoofed\r\n\r\n{}";
    var fwd_aw = std.Io.Writer.Allocating.init(alloc);
    defer fwd_aw.deinit();
    try writeForwardedRequestHeaders(&fwd_aw.writer, fwd_req, true, false);
    const fwd = fwd_aw.written();
    try std.testing.expect(std.mem.indexOf(u8, fwd, "Authorization: Bearer tok-123\r\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, fwd, "x-api-key: sk-ant\r\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, fwd, "anthropic-version: 2023-06-01\r\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, fwd, "Content-Encoding: gzip\r\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, fwd, "Host:") == null);
    try std.testing.expect(std.mem.indexOf(u8, fwd, "X-Hop-Custom:") == null);
    try std.testing.expect(std.mem.indexOf(u8, fwd, "Transfer-Encoding:") == null);
    try std.testing.expect(std.mem.indexOf(u8, fwd, "Expect:") == null);
    try std.testing.expect(std.mem.indexOf(u8, fwd, "Content-Type:") == null);
    try std.testing.expect(std.mem.indexOf(u8, fwd, "X-Hix2-Pd-Session:") == null);

    // >MAX_CONNECTION_OPTIONS custom Connection tokens are rejected in O(H).
    var many_conn = std.Io.Writer.Allocating.init(alloc);
    defer many_conn.deinit();
    try many_conn.writer.writeAll("GET /v1/models HTTP/1.1\r\nHost: x\r\nConnection: ");
    for (0..MAX_CONNECTION_OPTIONS + 1) |i| {
        if (i > 0) try many_conn.writer.writeAll(", ");
        try many_conn.writer.print("X-Opt-{d}", .{i});
    }
    try many_conn.writer.writeAll("\r\n\r\n");
    var sink_aw = std.Io.Writer.Allocating.init(alloc);
    defer sink_aw.deinit();
    try std.testing.expectError(
        error.TooManyConnectionOptions,
        writeForwardedRequestHeaders(&sink_aw.writer, many_conn.written(), false, false),
    );
}

test "BudgetAllocator caps dense JSON parsing allocations" {
    var budget = BudgetAllocator{ .child = std.testing.allocator, .limit = 1024 };
    const ba = budget.allocator();
    const big = try std.testing.allocator.alloc(u8, 4096);
    defer std.testing.allocator.free(big);
    @memset(big, '[');
    // Should fail cleanly with OutOfMemory under the 1 KiB cap instead of amplifying.
    try std.testing.expectError(
        error.OutOfMemory,
        std.json.parseFromSlice(std.json.Value, ba, big, .{}),
    );
    try std.testing.expectEqual(@as(usize, 0), budget.used);
}

test "extractHintsStreamingFallback preserves stream, max_tokens, and vision hints" {
    const alloc = std.testing.allocator;
    var hints = PromptHints{};
    extractHintsStreamingFallback(
        alloc,
        "{\"stream\":true,\"max_tokens\":321,\"prompt_cache_key\":\"k1\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"https://a.example/x.png\"}}]}]}",
        &hints,
    );
    try std.testing.expect(hints.stream);
    try std.testing.expect(hints.max_output_tokens_explicit);
    try std.testing.expectEqual(@as(u64, 321), hints.max_output_tokens);
    try std.testing.expectEqual(std.hash.Wyhash.hash(0, "k1"), hints.prompt_cache_key_hash.?);
    try std.testing.expect(hints.requires_vision);

    const media_aud = countMediaAndTextTokensRaw("{\"input_audio\":{\"data\":\"AAAA\"}}");
    try std.testing.expect(!media_aud.requires_vision);
    try std.testing.expectEqual(ESTIMATED_TOKENS_PER_AUDIO, media_aud.media_tokens);
    const big_txt = try alloc.alloc(u8, 4_000);
    defer alloc.free(big_txt);
    @memset(big_txt, 't');
    const big_b64 = try alloc.alloc(u8, 20_000);
    defer alloc.free(big_b64);
    @memset(big_b64, 'A');
    const mixed_json = try std.fmt.allocPrint(alloc, "{{\"text\":\"{s}\",\"input_audio\":{{\"data\":\"{s}\"}}}}", .{ big_txt, big_b64 });
    defer alloc.free(mixed_json);
    const mixed = countMediaAndTextTokensRaw(mixed_json);
    try std.testing.expectEqual(ESTIMATED_TOKENS_PER_AUDIO, mixed.media_tokens);
    try std.testing.expect(mixed.non_media_bytes >= 4_000);
    try std.testing.expect(mixed.non_media_bytes < 5_000);

    const raw_vframes = countMediaAndTextTokensRaw(
        "{\"video_url\":{\"frames\":[\"data:image/png;base64,AA==\",\"data:image/png;base64,AA==\",\"data:image/png;base64,AA==\",\"data:image/png;base64,AA==\",\"data:image/png;base64,AA==\",\"data:image/png;base64,AA==\"]}}",
    );
    try std.testing.expect(raw_vframes.requires_vision);
    try std.testing.expect(raw_vframes.media_tokens >= 6 * ESTIMATED_TOKENS_PER_IMAGE);

    // Plain text containing literal "image" or "video" must NOT trigger requires_vision.
    const plain_word = countMediaAndTextTokensRaw("{\"messages\":[{\"role\":\"user\",\"content\":\"image\"}]}");
    try std.testing.expect(!plain_word.requires_vision);
    try std.testing.expectEqual(@as(u64, 0), plain_word.media_tokens);
    var fb_plain = PromptHints{};
    extractHintsStreamingFallback(alloc, "{\"messages\":[{\"role\":\"user\",\"content\":\"video\"}]}", &fb_plain);
    try std.testing.expect(!fb_plain.requires_vision);

    // Deep nesting beyond stack capacity (128) must never panic.
    var deep_aw = std.Io.Writer.Allocating.init(alloc);
    defer deep_aw.deinit();
    for (0..200) |_| try deep_aw.writer.writeAll("{\"a\":");
    try deep_aw.writer.writeAll("[]");
    for (0..200) |_| try deep_aw.writer.writeByte('}');
    _ = countMediaAndTextTokensRaw(deep_aw.written());

    // Raw fallback preserves image-size hints (max_pixels and detail).
    const raw_hi_mp = countMediaAndTextTokensRaw(
        "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,AA==\",\"max_pixels\":16777216}}",
    );
    try std.testing.expect(raw_hi_mp.requires_vision);
    try std.testing.expectEqual(@as(u64, 16_384), raw_hi_mp.media_tokens);
    const raw_hi_det = countMediaAndTextTokensRaw(
        "{\"type\":\"image_url\",\"image_url\":{\"url\":\"https://a.example/x.png\",\"detail\":\"high\"}}",
    );
    try std.testing.expectEqual(ESTIMATED_TOKENS_PER_HIGH_RES_IMAGE, raw_hi_det.media_tokens);
    // Outer `detail` overrides nested `image_url.detail` in both field orders (matches DOM).
    const raw_outer_low_first = countMediaAndTextTokensRaw(
        "{\"type\":\"image_url\",\"detail\":\"low\",\"image_url\":{\"url\":\"https://a.example/x.png\",\"detail\":\"high\"}}",
    );
    try std.testing.expectEqual(ESTIMATED_TOKENS_PER_IMAGE, raw_outer_low_first.media_tokens);
    const raw_outer_low_last = countMediaAndTextTokensRaw(
        "{\"type\":\"image_url\",\"image_url\":{\"url\":\"https://a.example/x.png\",\"detail\":\"high\"},\"detail\":\"low\"}",
    );
    try std.testing.expectEqual(ESTIMATED_TOKENS_PER_IMAGE, raw_outer_low_last.media_tokens);
    const raw_outer_auto = countMediaAndTextTokensRaw(
        "{\"type\":\"image_url\",\"detail\":\"auto\",\"image_url\":{\"url\":\"https://a.example/x.png\",\"detail\":\"high\"}}",
    );
    try std.testing.expectEqual(ESTIMATED_TOKENS_PER_IMAGE, raw_outer_auto.media_tokens);

    // Plain-text `data:` URIs must stay in `non_media_bytes`, while media `data:` URIs are excluded.
    const payload = try alloc.alloc(u8, 256);
    defer alloc.free(payload);
    @memset(payload, 'A');
    const plain_data_body = try std.fmt.allocPrint(alloc, "{{\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"text\",\"text\":\"data:text/plain;base64,{s}\"}}]}}]}}", .{payload});
    defer alloc.free(plain_data_body);
    const plain_data_res = countMediaAndTextTokensRaw(plain_data_body);
    try std.testing.expect(!plain_data_res.requires_vision);
    try std.testing.expectEqual(plain_data_body.len, plain_data_res.non_media_bytes);

    const media_data_body = try std.fmt.allocPrint(alloc, "{{\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"data:image/png;base64,{s}\"}}}}]}}]}}", .{payload});
    defer alloc.free(media_data_body);
    const media_data_res = countMediaAndTextTokensRaw(media_data_body);
    try std.testing.expect(media_data_res.requires_vision);
    try std.testing.expect(media_data_res.non_media_bytes + 256 <= media_data_body.len);

    // Direct string media key value (`input_image` / `image_url`) still excludes `data:` URI.
    const direct_media_body = try std.fmt.allocPrint(alloc, "{{\"content\":[{{\"type\":\"input_image\",\"image_url\":\"data:image/png;base64,{s}\"}}]}}", .{payload});
    defer alloc.free(direct_media_body);
    const direct_media_res = countMediaAndTextTokensRaw(direct_media_body);
    try std.testing.expect(direct_media_res.requires_vision);
    try std.testing.expect(direct_media_res.non_media_bytes + 256 <= direct_media_body.len);
    try std.testing.expect(std.mem.indexOf(u8, CORS_HEADERS, "api-key") != null);
    try std.testing.expect(std.mem.indexOf(u8, CORS_HEADERS, "x-auth-token") != null);
    try std.testing.expect(std.mem.indexOf(u8, CORS_HEADERS, "x-access-token") != null);
}
