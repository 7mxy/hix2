//! `hix2 quality`: base-vs-quant LFM3 perplexity/KL/top-1 quality gate.
//!
//! Input preparation happens before GPU initialization so missing/empty tokenizer or corpus
//! inputs fail without touching the device. Evaluation itself delegates to `model/lfm3/ppl.zig`.
const std = @import("std");
const hal = @import("../hal/hal.zig");
const tokenizer = @import("../loader/tokenizer.zig");
const ppl = @import("../model/lfm3/ppl.zig");

pub const MAX_PPL_RATIO: f64 = 1.05;
pub const MAX_MEAN_KL: f64 = 0.02;
pub const MIN_TOP1_AGREE: f64 = 0.95;

const max_corpus_bytes: usize = 256 * 1024 * 1024;

pub const Inputs = struct {
    ids: []u32,

    pub fn deinit(self: *Inputs, allocator: std.mem.Allocator) void {
        allocator.free(self.ids);
    }
};

/// Read + encode `--text` with `--tokenizer` and apply `--max-tokens` truncation.
/// All user-facing failures are printed to `out` before returning `error.InvalidArgs`.
pub fn loadInputs(
    allocator: std.mem.Allocator,
    io: std.Io,
    tokenizer_path: []const u8,
    text_path: []const u8,
    max_tokens: ?usize,
    out: *std.Io.Writer,
) !Inputs {
    const text = std.Io.Dir.cwd().readFileAlloc(io, text_path, allocator, .limited(max_corpus_bytes)) catch |err| {
        try out.print("Error: failed to read --text corpus '{s}': {s}\n", .{ text_path, @errorName(err) });
        return error.InvalidArgs;
    };
    defer allocator.free(text);

    if (std.mem.trim(u8, text, " \t\r\n").len == 0) {
        try out.print("Error: --text corpus is empty: '{s}'\n", .{text_path});
        return error.InvalidArgs;
    }

    var tok = tokenizer.BpeTokenizer.loadFromFile(allocator, tokenizer_path) catch |err| {
        try out.print("Error: failed to load --tokenizer '{s}': {s} (expected HuggingFace tokenizer.json)\n", .{ tokenizer_path, @errorName(err) });
        return error.InvalidArgs;
    };
    defer tok.deinit();

    const encoded = tok.encode(allocator, text, true) catch |err| {
        try out.print("Error: failed to encode --text corpus '{s}' with --tokenizer '{s}': {s}\n", .{ text_path, tokenizer_path, @errorName(err) });
        return error.InvalidArgs;
    };

    if (max_tokens) |limit| {
        if (encoded.len > limit) {
            const trimmed = allocator.dupe(u32, encoded[0..limit]) catch |err| {
                allocator.free(encoded);
                return err;
            };
            allocator.free(encoded);
            if (trimmed.len < 2) {
                try out.print("Error: --text corpus '{s}' has fewer than 2 tokens after --max-tokens {d}\n", .{ text_path, limit });
                allocator.free(trimmed);
                return error.InvalidArgs;
            }
            return .{ .ids = trimmed };
        }
    }

    if (encoded.len < 2) {
        try out.print("Error: --text corpus '{s}' encoded to {d} token(s); quality evaluation requires at least 2 tokens\n", .{ text_path, encoded.len });
        allocator.free(encoded);
        return error.InvalidArgs;
    }
    return .{ .ids = encoded };
}

pub fn passesThresholds(report: ppl.Report) bool {
    return report.ppl_ratio <= MAX_PPL_RATIO and
        report.mean_kl <= MAX_MEAN_KL and
        report.top1_agree >= MIN_TOP1_AGREE;
}

pub fn run(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    base_pack: []const u8,
    quant_pack: []const u8,
    ids: []const u32,
    out_path: ?[]const u8,
    out: *std.Io.Writer,
) !ppl.Report {
    const report = try ppl.evaluate(
        allocator,
        io,
        device,
        q,
        sig,
        hsaco_dir,
        mem_kind,
        base_pack,
        quant_pack,
        ids,
        out_path,
        out,
    );

    const pass = passesThresholds(report);
    try out.print("[quality] ppl_base={d:.6} ppl_quant={d:.6} ppl_ratio={d:.6}\n", .{
        report.ppl_base,
        report.ppl_quant,
        report.ppl_ratio,
    });
    try out.print("[quality] mean_kl={d:.6} top1_agree={d:.6} n_tokens={d}\n", .{
        report.mean_kl,
        report.top1_agree,
        report.n_tokens,
    });
    try out.print("[{s}] quality_gate pass={s} (thresholds: ppl_ratio<={d:.2}, mean_kl<={d:.2}, top1_agree>={d:.2})\n", .{
        if (pass) "PASS" else "FAIL",
        if (pass) "true" else "false",
        MAX_PPL_RATIO,
        MAX_MEAN_KL,
        MIN_TOP1_AGREE,
    });
    try out.flush();

    if (!pass) return error.QualityGateFailed;
    return report;
}

test "loadInputs reports empty corpus and missing tokenizer clearly" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "empty.txt", .data = " \n\t\n" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "corpus.txt", .data = "hello quality gate\n" });

    var empty_path_buf: [256]u8 = undefined;
    const empty_path = try std.fmt.bufPrint(&empty_path_buf, ".zig-cache/tmp/{s}/empty.txt", .{tmp.sub_path});
    var corpus_path_buf: [256]u8 = undefined;
    const corpus_path = try std.fmt.bufPrint(&corpus_path_buf, ".zig-cache/tmp/{s}/corpus.txt", .{tmp.sub_path});
    var missing_tok_buf: [256]u8 = undefined;
    const missing_tok = try std.fmt.bufPrint(&missing_tok_buf, ".zig-cache/tmp/{s}/missing-tokenizer.json", .{tmp.sub_path});

    {
        var out_buf: [512]u8 = undefined;
        var out = std.Io.Writer.fixed(&out_buf);
        try std.testing.expectError(error.InvalidArgs, loadInputs(std.testing.allocator, std.testing.io, missing_tok, empty_path, null, &out));
        try std.testing.expect(std.mem.indexOf(u8, out_buf[0..out.end], "empty") != null);
    }
    {
        var out_buf: [512]u8 = undefined;
        var out = std.Io.Writer.fixed(&out_buf);
        try std.testing.expectError(error.InvalidArgs, loadInputs(std.testing.allocator, std.testing.io, missing_tok, corpus_path, null, &out));
        try std.testing.expect(std.mem.indexOf(u8, out_buf[0..out.end], "tokenizer") != null);
    }
}
