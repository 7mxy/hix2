const std = @import("std");
const model_config = @import("../loader/model_config.zig");
const api = @import("../server/openai_anthropic.zig");
const mm = @import("../server/multimodal_decode.zig");
const util = @import("util");
const spotlight_types = @import("spotlight_types.zig");
pub const TopLogprob = util.sampling.TopLogprob;
pub const PromptLogprobPos = util.sampling.PromptLogprobPos;
pub const PromptLogprobsResult = util.sampling.PromptLogprobsResult;
pub const MAX_SPOTLIGHT_PER_HEAD_CTX_TOKENS = spotlight_types.MAX_SPOTLIGHT_PER_HEAD_CTX_TOKENS;
pub const MAX_SPOTLIGHT_HEADS = spotlight_types.MAX_SPOTLIGHT_HEADS;
pub const SpotlightTokenLineEntry = spotlight_types.SpotlightTokenLineEntry;
pub const SpotlightTokenLineWeight = spotlight_types.SpotlightTokenLineWeight;
pub const normalizeSpotlightHeadWeights = spotlight_types.normalizeHeadWeights;

pub const ModelInfo = struct {
    arch: model_config.ModelArch = .inkling2_loop,
    quant_format: model_config.QuantFormat = .hi2_v4_1,
    chat_template: model_config.ChatTemplateKind = .inkling2,
    vocab_size: u32 = 200_058,
    max_seq_len: usize = 1_048_576,
    is_real_weights: bool = false,
    eos_token_ids: [4]u32 = .{ 0, 0, 0, 0 },
    eos_token_count: u8 = 0,
    image_token_id: u32 = 200_054,
    supports_vision: bool = false,
    vision_max_cells: usize = 0,
    vision_max_images: usize = 0,
    has_vcn: bool = false,
    has_hw_media: bool = false,
    /// When set, the server expands each image to `vision_start`, N image tokens, `vision_end` with N from this hook
    /// (width, height in pixels) instead of the ViT cell count.
    image_token_count: ?*const fn (width: u32, height: u32) u32 = null,
    /// Optional model-specific image token emitter (e.g. Pixtral row `[IMG]*w + [IMG_BREAK]` ... `[IMG_END]`).
    expand_image_tokens: ?*const fn (ctx: ?*const anyopaque, allocator: std.mem.Allocator, out: *std.ArrayList(u32), width: u32, height: u32) anyerror!void = null,
    expand_image_ctx: ?*const anyopaque = null,
    /// Audio input: `<|content_audio|>` expands to `vision_start`, N `audio_token_id`s (N from this hook, in 16 kHz
    /// samples), `vision_end`. Null = the model takes no audio.
    audio_token_count: ?*const fn (n_samples: usize) u32 = null,
    audio_token_id: u32 = 0,
    vision_start_id: u32 = 0,
    vision_end_id: u32 = 0,
    moe_topk_active: u32 = 0,
    moe_topk_trained: u32 = 0,
    moe_token_alpha_active: bool = false,
    is_d1: bool = false,
    is_audio_gen: bool = false,
    d1_attention: model_config.D1AttentionKind = .causal,
    d1_set_size: u32 = 4,
    d1_codes: u32 = 1,
    d1_numbers: bool = false,
    d1_vision_max_pixels: u32 = 1024 * 1024,
    d1_box_edges: model_config.D1BoxEdges = .median,
    d1_prompt: u32 = 1,
};

pub const TokenDelta = struct {
    req_id: u64,
    token_id: u32,
    /// False for slots that carry no text (speech frames, control tokens).
    emit_text: bool = true,
    /// 24 kHz mono PCM16 chunk produced by this slot; owned by the receiver (allocated with the allocator passed to
    /// `takeDeltas`).
    audio: ?[]i16 = null,
    finished: bool,
    finish_reason: []const u8,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_prompt_tokens: usize = 0,
    /// Log-probability of `token_id` when `sampling.logprobs` was requested; null otherwise.
    logprob: ?f32 = null,
    /// Top-K candidate log-probabilities owned by the receiver (allocated with `takeDeltas` allocator); null when unrequested.
    top_logprobs: ?[]TopLogprob = null,
};

pub const SpotlightThinking = spotlight_types.SpotlightThinking;
pub const SpotlightHeadWeight = spotlight_types.SpotlightHeadWeight;
pub const SpotlightQuerySlice = spotlight_types.SpotlightQuerySlice;
pub const SpotlightRequest = spotlight_types.SpotlightRequest;
pub const SpotlightHeadScores = spotlight_types.SpotlightHeadScores;
pub const SpotlightQueryScores = spotlight_types.SpotlightQueryScores;
pub const SpotlightResult = spotlight_types.SpotlightResult;
pub const SpotlightCompletion = spotlight_types.SpotlightCompletion;

pub const EngineBackend = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        enqueue: *const fn (
            ptr: *anyopaque,
            prompt_tokens: []const u32,
            images: []mm.DecodedImage,
            sampling: api.SamplingParams,
            eos_token_id: ?u32,
        ) anyerror!u64,
        cancelRequest: *const fn (ptr: *anyopaque, req_id: u64) bool,
        step: *const fn (ptr: *anyopaque) anyerror!bool,
        takeDeltas: *const fn (ptr: *anyopaque, allocator: std.mem.Allocator) anyerror![]TokenDelta,
        hasActiveWork: *const fn (ptr: *const anyopaque) bool,
        snapshotMetrics: *const fn (ptr: *const anyopaque) api.EngineMetricsSnapshot,
        modelInfo: *const fn (ptr: *const anyopaque) ModelInfo,
        clearRadixCache: *const fn (ptr: *anyopaque) void,
        formatProfileJson: ?*const fn (ptr: *const anyopaque, allocator: std.mem.Allocator) anyerror!?[]u8 = null,
        profSessionOpaque: ?*const fn (ptr: *const anyopaque) ?*anyopaque = null,
        supportsSpotlight: ?*const fn (ptr: *const anyopaque) bool = null,
        spotlightScore: ?*const fn (
            ptr: *anyopaque,
            allocator: std.mem.Allocator,
            req: SpotlightRequest,
        ) anyerror!SpotlightResult = null,
        enqueueSpotlight: ?*const fn (
            ptr: *anyopaque,
            req: SpotlightRequest,
        ) anyerror!u64 = null,
        cancelSpotlight: ?*const fn (ptr: *anyopaque, job_id: u64) bool = null,
        takeSpotlightResults: ?*const fn (
            ptr: *anyopaque,
            allocator: std.mem.Allocator,
        ) anyerror![]SpotlightCompletion = null,
        runDecisions: ?*const fn (ptr: *anyopaque, allocator: std.mem.Allocator, tok: ?*const anyopaque, body: []const u8) anyerror![]u8 = null,
        evalPromptLogprobs: ?*const fn (
            ptr: *anyopaque,
            allocator: std.mem.Allocator,
            prompt_tokens: []const u32,
            top_k: u32,
            sampling: api.SamplingParams,
            eos_token_id: ?u32,
        ) anyerror!PromptLogprobsResult = null,
    };

    pub fn enqueue(
        self: EngineBackend,
        prompt_tokens: []const u32,
        images: []mm.DecodedImage,
        sampling: api.SamplingParams,
        eos_token_id: ?u32,
    ) !u64 {
        return self.vtable.enqueue(self.ptr, prompt_tokens, images, sampling, eos_token_id);
    }

    pub fn cancelRequest(self: EngineBackend, req_id: u64) bool {
        return self.vtable.cancelRequest(self.ptr, req_id);
    }

    pub fn step(self: EngineBackend) !bool {
        return self.vtable.step(self.ptr);
    }

    pub fn takeDeltas(self: EngineBackend, allocator: std.mem.Allocator) ![]TokenDelta {
        return self.vtable.takeDeltas(self.ptr, allocator);
    }

    pub fn hasActiveWork(self: EngineBackend) bool {
        return self.vtable.hasActiveWork(self.ptr);
    }

    pub fn snapshotMetrics(self: EngineBackend) api.EngineMetricsSnapshot {
        return self.vtable.snapshotMetrics(self.ptr);
    }

    pub fn modelInfo(self: EngineBackend) ModelInfo {
        return self.vtable.modelInfo(self.ptr);
    }

    pub fn clearRadixCache(self: EngineBackend) void {
        self.vtable.clearRadixCache(self.ptr);
    }

    pub fn formatProfileJson(self: EngineBackend, allocator: std.mem.Allocator) !?[]u8 {
        if (self.vtable.formatProfileJson) |f| return f(self.ptr, allocator);
        return null;
    }

    pub fn profSessionOpaque(self: EngineBackend) ?*anyopaque {
        if (self.vtable.profSessionOpaque) |f| return f(self.ptr);
        return null;
    }

    pub fn supportsSpotlight(self: EngineBackend) bool {
        if (self.vtable.supportsSpotlight) |f| return f(self.ptr);
        return self.vtable.spotlightScore != null;
    }

    pub fn spotlightScore(
        self: EngineBackend,
        allocator: std.mem.Allocator,
        req: SpotlightRequest,
    ) !SpotlightResult {
        const f = self.vtable.spotlightScore orelse return error.SpotlightNotSupported;
        return f(self.ptr, allocator, req);
    }

    pub fn supportsAsyncSpotlight(self: EngineBackend) bool {
        return self.supportsSpotlight() and
            self.vtable.enqueueSpotlight != null and
            self.vtable.cancelSpotlight != null and
            self.vtable.takeSpotlightResults != null;
    }

    pub fn enqueueSpotlight(self: EngineBackend, req: SpotlightRequest) !u64 {
        const f = self.vtable.enqueueSpotlight orelse return error.SpotlightNotSupported;
        return f(self.ptr, req);
    }

    pub fn cancelSpotlight(self: EngineBackend, job_id: u64) bool {
        const f = self.vtable.cancelSpotlight orelse return false;
        return f(self.ptr, job_id);
    }

    pub fn takeSpotlightResults(self: EngineBackend, allocator: std.mem.Allocator) ![]SpotlightCompletion {
        const f = self.vtable.takeSpotlightResults orelse return allocator.alloc(SpotlightCompletion, 0);
        return f(self.ptr, allocator);
    }

    pub fn runDecisions(self: EngineBackend, allocator: std.mem.Allocator, tok: ?*const anyopaque, body: []const u8) ![]u8 {
        const f = self.vtable.runDecisions orelse return error.UnsupportedOperation;
        return f(self.ptr, allocator, tok, body);
    }

    pub fn supportsPromptLogprobs(self: EngineBackend) bool {
        return self.vtable.evalPromptLogprobs != null;
    }

    pub fn evalPromptLogprobs(
        self: EngineBackend,
        allocator: std.mem.Allocator,
        prompt_tokens: []const u32,
        top_k: u32,
        sampling: api.SamplingParams,
        eos_token_id: ?u32,
    ) !PromptLogprobsResult {
        const f = self.vtable.evalPromptLogprobs orelse return error.UnsupportedOperation;
        return f(self.ptr, allocator, prompt_tokens, top_k, sampling, eos_token_id);
    }

    /// Generates an `EngineBackend` vtable shim for any engine type `T` implementing
    /// `enqueue`, `cancelRequest`, `step`, `takeDeltas`, `hasActiveWork`,
    /// `snapshotMetrics`, `modelInfo`, and `clearRadixCache` (plus optional profiling hooks).
    pub fn from(comptime T: type, ptr: *T) EngineBackend {
        const Shim = struct {
            fn sEnqueue(p: *anyopaque, prompt_tokens: []const u32, images: []mm.DecodedImage, sampling: api.SamplingParams, eos_token_id: ?u32) anyerror!u64 {
                return @as(*T, @ptrCast(@alignCast(p))).enqueue(prompt_tokens, images, sampling, eos_token_id);
            }
            fn sCancelRequest(p: *anyopaque, req_id: u64) bool {
                return @as(*T, @ptrCast(@alignCast(p))).cancelRequest(req_id);
            }
            fn sStep(p: *anyopaque) anyerror!bool {
                return @as(*T, @ptrCast(@alignCast(p))).step();
            }
            fn sTakeDeltas(p: *anyopaque, allocator: std.mem.Allocator) anyerror![]TokenDelta {
                return @as(*T, @ptrCast(@alignCast(p))).takeDeltas(allocator);
            }
            fn sHasActiveWork(p: *const anyopaque) bool {
                return @as(*const T, @ptrCast(@alignCast(p))).hasActiveWork();
            }
            fn sSnapshotMetrics(p: *const anyopaque) api.EngineMetricsSnapshot {
                return @as(*const T, @ptrCast(@alignCast(p))).snapshotMetrics();
            }
            fn sModelInfo(p: *const anyopaque) ModelInfo {
                return @as(*const T, @ptrCast(@alignCast(p))).modelInfo();
            }
            fn sClearRadixCache(p: *anyopaque) void {
                @as(*T, @ptrCast(@alignCast(p))).clearRadixCache();
            }
            fn sFormatProfileJson(p: *const anyopaque, allocator: std.mem.Allocator) anyerror!?[]u8 {
                if (comptime @hasDecl(T, "formatProfileJson")) {
                    return @as(*const T, @ptrCast(@alignCast(p))).formatProfileJson(allocator);
                }
                return null;
            }
            fn sProfSessionOpaque(p: *const anyopaque) ?*anyopaque {
                if (comptime @hasDecl(T, "profSessionOpaque")) {
                    return @as(*const T, @ptrCast(@alignCast(p))).profSessionOpaque();
                }
                return null;
            }
            fn sSupportsSpotlight(p: *const anyopaque) bool {
                return @as(*const T, @ptrCast(@alignCast(p))).supportsSpotlight();
            }
            fn sSpotlightScore(p: *anyopaque, allocator: std.mem.Allocator, req: SpotlightRequest) anyerror!SpotlightResult {
                return @as(*T, @ptrCast(@alignCast(p))).spotlightScore(allocator, req);
            }
            fn sEnqueueSpotlight(p: *anyopaque, req: SpotlightRequest) anyerror!u64 {
                return @as(*T, @ptrCast(@alignCast(p))).enqueueSpotlight(req);
            }
            fn sCancelSpotlight(p: *anyopaque, job_id: u64) bool {
                return @as(*T, @ptrCast(@alignCast(p))).cancelSpotlight(job_id);
            }
            fn sTakeSpotlightResults(p: *anyopaque, allocator: std.mem.Allocator) anyerror![]SpotlightCompletion {
                return @as(*T, @ptrCast(@alignCast(p))).takeSpotlightResults(allocator);
            }
            fn sRunDecisions(p: *anyopaque, allocator: std.mem.Allocator, tok: ?*const anyopaque, body: []const u8) anyerror![]u8 {
                if (comptime @hasDecl(T, "runDecisions")) {
                    return @as(*T, @ptrCast(@alignCast(p))).runDecisions(allocator, tok, body);
                }
                return error.UnsupportedOperation;
            }
            fn sEvalPromptLogprobs(
                p: *anyopaque,
                allocator: std.mem.Allocator,
                prompt_tokens: []const u32,
                top_k: u32,
                sampling: api.SamplingParams,
                eos_token_id: ?u32,
            ) anyerror!PromptLogprobsResult {
                return @as(*T, @ptrCast(@alignCast(p))).evalPromptLogprobs(allocator, prompt_tokens, top_k, sampling, eos_token_id);
            }
            const vtable = VTable{
                .enqueue = sEnqueue,
                .cancelRequest = sCancelRequest,
                .step = sStep,
                .takeDeltas = sTakeDeltas,
                .hasActiveWork = sHasActiveWork,
                .snapshotMetrics = sSnapshotMetrics,
                .modelInfo = sModelInfo,
                .clearRadixCache = sClearRadixCache,
                .formatProfileJson = sFormatProfileJson,
                .profSessionOpaque = sProfSessionOpaque,
                .supportsSpotlight = if (@hasDecl(T, "supportsSpotlight")) sSupportsSpotlight else null,
                .spotlightScore = if (@hasDecl(T, "spotlightScore")) sSpotlightScore else null,
                .enqueueSpotlight = if (@hasDecl(T, "enqueueSpotlight")) sEnqueueSpotlight else null,
                .cancelSpotlight = if (@hasDecl(T, "cancelSpotlight")) sCancelSpotlight else null,
                .takeSpotlightResults = if (@hasDecl(T, "takeSpotlightResults")) sTakeSpotlightResults else null,
                .runDecisions = sRunDecisions,
                .evalPromptLogprobs = if (@hasDecl(T, "evalPromptLogprobs")) sEvalPromptLogprobs else null,
            };
        };
        return .{ .ptr = ptr, .vtable = &Shim.vtable };
    }

    /// Generates an `EngineBackend` vtable shim for an encoder-only Spotlight scoring model `T`
    /// (such as `modernbert.engine.ModernBertEngine`) that implements `spotlightScore(allocator, req)`.
    /// Autoregressive decode methods return `error.EncoderOnlyModel` / no-op so encoder modules
    /// remain decoupled from generative server internals.
    pub fn fromSpotlightEncoder(comptime T: type, ptr: *T) EngineBackend {
        const Shim = struct {
            fn sEnqueue(_: *anyopaque, _: []const u32, _: []mm.DecodedImage, _: api.SamplingParams, _: ?u32) anyerror!u64 {
                return error.EncoderOnlyModel;
            }
            fn sCancelRequest(_: *anyopaque, _: u64) bool {
                return false;
            }
            fn sStep(_: *anyopaque) anyerror!bool {
                return false;
            }
            fn sTakeDeltas(_: *anyopaque, _: std.mem.Allocator) anyerror![]TokenDelta {
                return &.{};
            }
            fn sHasActiveWork(_: *const anyopaque) bool {
                return false;
            }
            fn sSnapshotMetrics(_: *const anyopaque) api.EngineMetricsSnapshot {
                return .{};
            }
            fn sModelInfo(p: *const anyopaque) ModelInfo {
                const eng: *const T = @ptrCast(@alignCast(p));
                if (comptime @hasDecl(T, "modelInfo")) {
                    return eng.modelInfo();
                }
                var eos_ids: [4]u32 = .{ 0, 0, 0, 0 };
                var eos_count: u8 = 0;
                if (comptime @hasField(T, "cfg")) {
                    if (@hasField(@TypeOf(eng.cfg), "eos_token_id")) {
                        eos_ids[0] = eng.cfg.eos_token_id;
                        eos_count = 1;
                    }
                    return .{
                        .arch = .modernbert,
                        .quant_format = .none,
                        .vocab_size = if (@hasField(@TypeOf(eng.cfg), "vocab_size")) eng.cfg.vocab_size else 256_000,
                        // Overlapping sliding-window chunking supports up to 262K tokens per Stencil request.
                        .max_seq_len = 262_144,
                        .is_real_weights = true,
                        .eos_token_ids = eos_ids,
                        .eos_token_count = eos_count,
                    };
                }
                return .{
                    .arch = .modernbert,
                    .quant_format = .none,
                    .max_seq_len = 262_144,
                    .is_real_weights = true,
                };
            }
            fn sClearRadixCache(_: *anyopaque) void {}
            fn sFormatProfileJson(_: *const anyopaque, _: std.mem.Allocator) anyerror!?[]u8 {
                return null;
            }
            fn sProfSessionOpaque(_: *const anyopaque) ?*anyopaque {
                return null;
            }
            fn sSupportsSpotlight(p: *const anyopaque) bool {
                if (comptime @hasDecl(T, "supportsSpotlight")) {
                    return @as(*const T, @ptrCast(@alignCast(p))).supportsSpotlight();
                }
                return true;
            }
            fn sSpotlightScore(p: *anyopaque, allocator: std.mem.Allocator, req: SpotlightRequest) anyerror!SpotlightResult {
                return @as(*T, @ptrCast(@alignCast(p))).spotlightScore(allocator, req);
            }
            fn sEnqueueSpotlight(p: *anyopaque, req: SpotlightRequest) anyerror!u64 {
                return @as(*T, @ptrCast(@alignCast(p))).enqueueSpotlight(req);
            }
            fn sCancelSpotlight(p: *anyopaque, job_id: u64) bool {
                return @as(*T, @ptrCast(@alignCast(p))).cancelSpotlight(job_id);
            }
            fn sTakeSpotlightResults(p: *anyopaque, allocator: std.mem.Allocator) anyerror![]SpotlightCompletion {
                return @as(*T, @ptrCast(@alignCast(p))).takeSpotlightResults(allocator);
            }
            const vtable = VTable{
                .enqueue = sEnqueue,
                .cancelRequest = sCancelRequest,
                .step = sStep,
                .takeDeltas = sTakeDeltas,
                .hasActiveWork = sHasActiveWork,
                .snapshotMetrics = sSnapshotMetrics,
                .modelInfo = sModelInfo,
                .clearRadixCache = sClearRadixCache,
                .formatProfileJson = sFormatProfileJson,
                .profSessionOpaque = sProfSessionOpaque,
                .supportsSpotlight = sSupportsSpotlight,
                .spotlightScore = sSpotlightScore,
            };
        };
        return .{ .ptr = ptr, .vtable = &Shim.vtable };
    }
};

pub const EosSet = struct {
    ids: [4]u32 = .{ 0, 0, 0, 0 },
    count: u8 = 0,

    pub fn set(self: *EosSet, ids: []const u32) void {
        self.count = 0;
        for (ids) |id| {
            var dup = false;
            for (self.ids[0..self.count]) |ex| {
                if (ex == id) {
                    dup = true;
                    break;
                }
            }
            if (!dup and self.count < self.ids.len) {
                self.ids[self.count] = id;
                self.count += 1;
            }
        }
    }

    pub fn contains(self: *const EosSet, req_eos: ?u32, tok: u32) bool {
        if (req_eos) |eid| {
            if (tok == eid) return true;
        }
        for (self.ids[0..self.count]) |eid| {
            if (tok == eid) return true;
        }
        return false;
    }

    pub fn slice(self: *const EosSet) []const u32 {
        return self.ids[0..self.count];
    }
};

test "EosSet deduplicates and matches per-request and default EOS tokens" {
    var eos = EosSet{};
    eos.set(&.{ 1, 2, 1, 3, 4, 5 });
    try std.testing.expectEqual(@as(u8, 4), eos.count);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4 }, eos.slice());
    try std.testing.expect(eos.contains(null, 2));
    try std.testing.expect(eos.contains(99, 99));
    try std.testing.expect(!eos.contains(99, 5));
}

test "EngineBackend.from dispatches through type-erased vtable" {
    const Dummy = struct {
        active: bool = true,
        cleared: bool = false,
        cancelled: u64 = 0,

        pub fn enqueue(_: *@This(), _: []const u32, _: []mm.DecodedImage, _: api.SamplingParams, _: ?u32) anyerror!u64 {
            return 42;
        }
        pub fn cancelRequest(self: *@This(), req_id: u64) bool {
            self.cancelled = req_id;
            return true;
        }
        pub fn step(_: *@This()) anyerror!bool {
            return false;
        }
        pub fn takeDeltas(_: *@This(), _: std.mem.Allocator) anyerror![]TokenDelta {
            return &.{};
        }
        pub fn hasActiveWork(self: *const @This()) bool {
            return self.active;
        }
        pub fn snapshotMetrics(_: *const @This()) api.EngineMetricsSnapshot {
            return .{};
        }
        pub fn modelInfo(_: *const @This()) ModelInfo {
            return .{ .vocab_size = 777 };
        }
        pub fn clearRadixCache(self: *@This()) void {
            self.cleared = true;
        }
    };
    var d = Dummy{};
    const b = EngineBackend.from(Dummy, &d);
    try std.testing.expectEqual(@as(u64, 42), try b.enqueue(&.{1}, &.{}, .{}, null));
    try std.testing.expect(b.cancelRequest(7));
    try std.testing.expectEqual(@as(u64, 7), d.cancelled);
    try std.testing.expect(!(try b.step()));
    try std.testing.expect(b.hasActiveWork());
    try std.testing.expectEqual(@as(u32, 777), b.modelInfo().vocab_size);
    b.clearRadixCache();
    try std.testing.expect(d.cleared);
}

test "EngineBackend.fromSpotlightEncoder dispatches spotlightScore cleanly" {
    const DummyEncoder = struct {
        cfg: struct {
            vocab_size: u32 = 256_000,
            max_position_embeddings: usize = 8192,
            eos_token_id: u32 = 1,
        } = .{},

        pub fn spotlightScore(_: *@This(), allocator: std.mem.Allocator, req: SpotlightRequest) !SpotlightResult {
            const n_ctx = req.ctx_tok_end - req.ctx_tok_start;
            const q_scores = try allocator.alloc(SpotlightQueryScores, req.queries.len);
            for (q_scores, 0..) |*qs, qi| {
                const scores = try allocator.alloc(f32, n_ctx);
                for (scores, 0..) |*s, i| s.* = if (i == 0 and qi == 0) 0.9 else 0.1;
                qs.* = .{ .token_scores = scores };
            }
            return .{ .query_scores = q_scores };
        }
    };

    var enc = DummyEncoder{};
    const b = EngineBackend.fromSpotlightEncoder(DummyEncoder, &enc);
    try std.testing.expect(b.supportsSpotlight());
    try std.testing.expectEqual(model_config.ModelArch.modernbert, b.modelInfo().arch);
    try std.testing.expectEqual(@as(u32, 256_000), b.modelInfo().vocab_size);
    try std.testing.expectError(error.EncoderOnlyModel, b.enqueue(&.{1}, &.{}, .{}, null));
    try std.testing.expect(!(try b.step()));
    try std.testing.expect(!b.hasActiveWork());

    const q_slices = [_]SpotlightQuerySlice{
        .{ .tokens = &.{ 30, 1 }, .probe_start = 0, .probe_end = 1 },
    };
    var res = try b.spotlightScore(std.testing.allocator, .{
        .prefix_tokens = &.{ 2, 10, 20 },
        .ctx_tok_start = 1,
        .ctx_tok_end = 3,
        .queries = &q_slices,
    });
    defer res.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 1), res.query_scores.len);
    try std.testing.expectEqual(@as(usize, 2), res.query_scores[0].token_scores.len);
    try std.testing.expectApproxEqAbs(@as(f32, 0.9), res.query_scores[0].token_scores[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.1), res.query_scores[0].token_scores[1], 1e-6);
}
