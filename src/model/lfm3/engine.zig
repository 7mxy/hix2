//! LFM3-Omni text engine behind `EngineBackend`: request slots (one `SeqState` each) stepped round-robin on the
//! shared `Runner`. Prefill runs in `max_chunk`-token chunks on the tiled path; decode is one token per slot per step.
//! Prefix cache: a slot keeps its KV and a conv-ring snapshot at every prefill chunk end and at request end, so an
//! idle slot is a cache entry. A new prompt reuses the longest snapshot position inside its common prefix with any
//! slot (KV copied device-to-device into a free slot, or the source slot adopted when it is the only idle one).
const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const fitq_loader_common = @import("../../loader/fitq_loader_common.zig");
const model_config = @import("../../loader/model_config.zig");
const tok_mod = @import("../../loader/tokenizer.zig");
const backend_mod = @import("../backend.zig");
const api = @import("../../server/openai_anthropic.zig");
const systemone_api = @import("../../server/systemone_api.zig");
const mm = @import("../../server/multimodal_decode.zig");
const runner = @import("runner.zig");
const cfgm = @import("config.zig");
const loader_mod = @import("loader.zig");
const spotlight_head_mod = @import("spotlight_head.zig");
const vision_mod = @import("vision.zig");
const audio_mod = @import("audio.zig");
const speech_mod = @import("speech.zig");
const depth_mod = @import("depth.zig");
const prep = @import("image_prep.zig");
const vcn = @import("../../hal/vcn.zig");
const metal_hal = @import("../../hal/metal_hal.zig");
const metal_media = @import("../../hal/metal_media.zig");
const vcn_pool_mod = @import("../vcn_vision_pool.zig");
const chunk_policy = @import("../../sched/chunk_policy.zig");
const prof_mod = @import("../../sched/prof.zig");
const glp_runtime = @import("../glp_runtime.zig");
const d1_cal = @import("../d1/calibration.zig");
const d1_engine = @import("../d1/engine.zig");
const kv_pager = @import("../../mem/kv_pager.zig");

const C = cfgm.Lfm3Config;

/// Upper bound of the VRAM `loadWeights` consumes (measured 3.2 GiB for the text backbone).
/// Largest decode batch per step (rows of the batched GEMV head are limited by `Runner.max_batch`).
pub const max_batch_slots = 16;

/// Conv-ring snapshots one slot can hold: one per chunk end plus the prompt end, hit boundary and request end.
fn snapCap(cfg: EngineConfig) usize {
    return cfg.max_seq_len / cfg.max_chunk + 4;
}

const weights_budget: usize = 3584 * 1024 * 1024;

pub const EngineConfig = struct {
    max_seq_len: u32 = 32768,
    max_chunk: u32 = 512,
    max_active_seqs: usize = 4,
    served_model_name: []const u8 = "lfm3",
    /// Load the vision tower when the pack has one.
    vision: bool = true,
    max_image_patches: u32 = 8192,
    /// Load the audio encoder when the pack has one.
    audio: bool = true,
    /// Load the speech decoder (depthformer + LiquidCodec) when the pack has one.
    speech: bool = true,
    enforce_zero_eager_decode: bool = false,
    lm_head_i8: bool = false,
    steer_file: ?[]const u8 = null,
    steer_alpha: ?f32 = null,
    steer_layers: ?[]const u8 = null,
    steer_allow_hook_mismatch: bool = false,
    steer_vram_bytes: usize = 0,
    spotlight_head_path: ?[]const u8 = null,
    weights_bytes_override: usize = 0,
    is_d1: bool = false,
    kv_mode: kv_pager.KvCacheMode = .fp16,
};

pub const image_token_id: u32 = 125030;
pub const vision_start_id: u32 = 125009;
pub const vision_end_id: u32 = 125010;
pub const audio_token_id: u32 = 125031;
const text_end_id: u32 = 125014;
const im_end_id: u32 = 124900;
const audio_start_id: u32 = 125012;
const mixed_start_id: u32 = 125015;
/// Image tokens one request may carry (embeddings stay on the device until its chunks are prefilled).
const max_image_tokens: u32 = 4096;
const img_emb_bytes: usize = @as(usize, max_image_tokens) * vision_mod.out_dim * 2;

/// Off-arena device VRAM taken by GLP steering tensors when `--steer-file` is configured.
pub fn steerVramBytes(cfg: EngineConfig) usize {
    if (cfg.steer_file == null) return 0;
    if (cfg.steer_vram_bytes > 0) return cfg.steer_vram_bytes;
    return glp_runtime.estimateMaxDeviceVramBytes(C.layers, C.hidden, 1);
}

/// VRAM reserved inside `Lfm3Engine.arena`: weights + activations + one `SeqState` per slot.
pub fn estimateArenaVramBytes(cfg: EngineConfig) usize {
    const vis: usize = (if (cfg.vision) vision_mod.Vision.weights_bytes + vision_mod.Vision.bytes(cfg.max_image_patches) else 0) + (if (cfg.audio) audio_mod.Audio.weights_bytes + audio_mod.Audio.bytes() else 0) + (if (cfg.vision or cfg.audio) cfg.max_active_seqs * (img_emb_bytes + 256) else 0) + (if (cfg.speech) speech_mod.Speech.weights_bytes + speech_mod.Speech.bytes() + 8192 + cfg.max_active_seqs * 4352 else 0);
    const wb: usize = if (cfg.weights_bytes_override > 0) cfg.weights_bytes_override else weights_budget;
    const d1_bytes: usize = if (cfg.is_d1) @as(usize, cfg.max_chunk) * 4 + 256 else 0;
    return vis + d1_bytes + wb + runner.Runner.bytes(cfg.max_chunk, @intCast(cfg.max_active_seqs)) + @as(usize, cfg.max_chunk) * C.hidden * 2 +
        cfg.max_active_seqs * (runner.SeqState.bytesForMode(cfg.max_seq_len, cfg.kv_mode) + snapCap(cfg) * runner.SeqState.conv_bytes + 1280) + 4 * 1024 * 1024;
}

/// Total device VRAM the engine will take: arena allocations plus off-arena GLP steering tensors.
pub fn estimateVramBytes(cfg: EngineConfig) usize {
    return estimateArenaVramBytes(cfg) + steerVramBytes(cfg);
}

/// A run of image placeholder tokens in the prompt and the image behind it.
const Run = struct { start: u32, len: u32, img: u32, emb_off: u32, audio: bool = false, encoded: bool = false };

const Waiting = struct {
    req_id: u64,
    prompt_tokens: []u32,
    /// Cache keys: the prompt, with image tokens replaced by content hashes.
    keys: []u32,
    images: []mm.DecodedImage,
    runs: []Run,
    sampling: api.SamplingParams,
    eos_token_id: ?u32,
};

const SpeechMode = enum { text, audio, inter };

/// Per-request speech state machine (modeling_lfm3_omni `_generate`): 6 text slots, 12 audio frames, repeating until
/// the text slot that emits `<|text_end|>`, then frames until an end-of-audio frame.
const SpeechState = struct {
    mode: SpeechMode = .text,
    speaking: bool = false,
    text_done: bool = false,
    slots_left: u32 = 6,
    hist: depth_mod.History = .{},
    rng: std.Random.DefaultPrng = std.Random.DefaultPrng.init(0),
    frames: std.ArrayList(speech_mod.Frame) = .empty,
    emitted: usize = 0,
};

const Slot = struct {
    state: runner.SeqState,
    sp: SpeechState = .{},
    /// Codebook-sum embedding of the frame just produced; fed as the next decode input.
    fb: arena_mod.VramSlice = undefined,
    fb_pending: bool = false,
    in_use: bool = false,
    req_id: u64 = 0,
    history: std.ArrayList(u32) = .empty,
    sampling: api.SamplingParams = .{},
    eos_token_id: ?u32 = null,
    prompt_len: usize = 0,
    processed_pos: usize = 0,
    generated_count: usize = 0,
    cached_prompt_tokens: usize = 0,
    keys: std.ArrayList(u32) = .empty,
    images: []mm.DecodedImage = &.{},
    runs: []Run = &.{},
    img_emb: arena_mod.VramSlice = undefined,
    /// Conv-ring snapshots (ascending token positions); snap `i` lives at `snap.va + i * conv_bytes`.
    snap: arena_mod.VramSlice = undefined,
    snap_pos: std.ArrayList(u32) = .empty,
    steer_cache_salt: u128 = 0,
    kv_copy_descs: arena_mod.VramSlice = undefined,
    last_used: u64 = 0,
};

const MultimodalPack = struct {
    pack: hix2pack.Hix2PackStream,
    tmp_path: ?[]u8 = null,
    allocator: std.mem.Allocator,
    io: std.Io,

    fn deinit(self: *MultimodalPack) void {
        self.pack.deinit();
        if (self.tmp_path) |tp| {
            std.Io.Dir.cwd().deleteFile(self.io, tp) catch {};
            self.allocator.free(tp);
            self.tmp_path = null;
        }
    }
};

var mm_tmp_seq = std.atomic.Value(u64).init(0);

fn isLfm3MultimodalRecord(name: []const u8, want_vision: bool, want_audio: bool, want_speech: bool) bool {
    if (want_vision and std.mem.startsWith(u8, name, "model.vision_tower.")) return true;
    if (want_audio and std.mem.startsWith(u8, name, "model.audio_encoder.")) return true;
    if (want_speech and (std.mem.startsWith(u8, name, "model.depth_decoder.") or
        std.mem.startsWith(u8, name, "audio_tokenizer.") or
        std.mem.eql(u8, name, "model.codebook_embedding.weight"))) return true;
    return false;
}

fn openFitq2SiblingMultimodalPack(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
) ?hix2pack.Hix2PackStream {
    const candidates = [_][]const u8{
        "multimodal.hix2pack",
        "model.hix2pack",
        "lfm3.hix2pack",
        "lfm3-omni.hix2pack",
    };
    for (candidates) |cand| {
        const p = std.fs.path.join(allocator, &.{ dir_path, cand }) catch continue;
        defer allocator.free(p);
        std.Io.Dir.cwd().access(io, p, .{}) catch continue;
        return hix2pack.Hix2PackStream.open(allocator, p, false, false) catch continue;
    }
    return null;
}

fn openMultimodalPack(
    allocator: std.mem.Allocator,
    io: std.Io,
    pack_path: []const u8,
    is_fitq2: bool,
    cfg: EngineConfig,
) !?MultimodalPack {
    if (!cfg.vision and !cfg.audio and !cfg.speech) return null;
    if (!is_fitq2) {
        return .{
            .pack = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false),
            .allocator = allocator,
            .io = io,
        };
    }

    const dir_path = fitq_loader_common.fitq2DirPath(pack_path);
    if (openFitq2SiblingMultimodalPack(allocator, io, dir_path)) |pack| {
        return .{
            .pack = pack,
            .allocator = allocator,
            .io = io,
        };
    }

    var opened = try fitq_loader_common.openFitq2ContainerAndConfig(allocator, io, dir_path, null, false);
    defer opened.c.close();
    const idx = opened.c.index();
    const has_vision = cfg.vision and idx.find("model.vision_tower.patchifier.weight") != null;
    const has_audio = cfg.audio and idx.find("model.audio_encoder.downsample.conv_in.weight") != null;
    const has_speech = cfg.speech and idx.find("model.depth_decoder.depth_linear.weight") != null and
        idx.find("audio_tokenizer.decoder.lin.weight") != null;
    if (!has_vision and !has_audio and !has_speech) return null;

    var plan = std.ArrayList(hix2pack.PackPlanItem).empty;
    defer plan.deinit(allocator);
    var rec_names = std.ArrayList([]const u8).empty;
    defer rec_names.deinit(allocator);
    for (opened.c.head.records) |*rec| {
        if (!isLfm3MultimodalRecord(rec.name, has_vision, has_audio, has_speech)) continue;
        switch (rec.kind) {
            .exact, .int8row, .@"packed", .plain8 => {},
            else => continue,
        }
        var elems: u64 = 1;
        for (rec.shapeSlice()) |d| elems *= @intCast(d);
        try plan.append(allocator, .{
            .name = rec.name,
            .dtype = .f16,
            .shape = rec.shapeSlice(),
            .byte_len = elems * 2,
        });
        try rec_names.append(allocator, rec.name);
    }
    if (plan.items.len == 0) return null;

    const seq = mm_tmp_seq.fetchAdd(1, .monotonic);
    const tmp_path = try std.fmt.allocPrint(allocator, "/tmp/hix2_lfm3_mm_{d}_{d}.hix2pack", .{ util.common.getPid(), seq });
    errdefer {
        std.Io.Dir.cwd().deleteFile(io, tmp_path) catch {};
        allocator.free(tmp_path);
    }

    const src = fitq_loader_common.Fitq2Source{
        .head = &opened.c.head,
        .c_opt = &opened.c,
        .dir_path = opened.dir_path,
    };
    {
        var writer = try hix2pack.PackStreamWriter.beginExclusive(allocator, tmp_path, .{
            .hidden_size = C.hidden,
            .num_layers = C.layers,
            .vocab_size = C.vocab_size,
            .flags = hix2pack.PACK_FLAG_ARCH_LFM3,
        }, plan.items);
        defer writer.deinit();
        for (rec_names.items) |rname| {
            const vals = try src.decodeToF32Alloc(allocator, rname);
            defer allocator.free(vals);
            const f16_u16 = try allocator.alloc(u16, vals.len);
            defer allocator.free(f16_u16);
            for (vals, 0..) |v, i| f16_u16[i] = @bitCast(@as(f16, @floatCast(v)));
            try writer.writeNextEntry(rname, std.mem.sliceAsBytes(f16_u16));
        }
        _ = try writer.finish();
    }

    return .{
        .pack = try hix2pack.Hix2PackStream.open(allocator, tmp_path, false, false),
        .tmp_path = tmp_path,
        .allocator = allocator,
        .io = io,
    };
}

pub const Lfm3Engine = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    cfg: EngineConfig,
    arena: arena_mod.VramArena,
    rn: runner.Runner,
    vision: ?vision_mod.Vision = null,
    audio: ?audio_mod.Audio = null,
    speech: ?speech_mod.Speech = null,
    speech_h: arena_mod.VramSlice = undefined,
    vcn_ctx: ?vcn.VcnContext = null,
    vcn_pool: ?vcn_pool_mod.VcnVisionPool = null,
    metal_media_ctx: ?metal_media.MediaContext = null,
    metal_media_k: ?metal_media.VisionMediaKernels = null,
    metal_hal_ref: ?*metal_hal.MetalHal = null,
    h: arena_mod.VramSlice,
    ids_scratch: []u32,
    slots: []Slot,
    waiting: std.ArrayList(Waiting) = .empty,
    deltas: std.ArrayList(backend_mod.TokenDelta) = .empty,
    next_req_id: u64 = 1,
    eos: backend_mod.EosSet = .{},
    total_prefill_tokens_computed: u64 = 0,
    total_decode_steps: u64 = 0,
    total_requests_completed: u64 = 0,
    total_requests_cancelled: u64 = 0,
    total_prefix_hits: u64 = 0,
    total_prefix_hit_tokens: u64 = 0,
    total_vision_calls: u64 = 0,
    total_vcn_decodes: u64 = 0,
    total_metal_media_decodes: u64 = 0,
    tick: u64 = 0,
    mixed_policy: chunk_policy.MixedBatchPolicy,
    prof: ?*prof_mod.ProfSession = null,
    spotlight_head: ?spotlight_head_mod.SpotlightHead = null,
    model_cfg: model_config.ModelConfig = model_config.defaultsForArch(.lfm3_omni),
    calibration: ?d1_cal.Calibration = null,
    d1_groups: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },

    pub fn initFromPack(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        cfg: EngineConfig,
    ) !*Lfm3Engine {
        const eng = try allocator.create(Lfm3Engine);
        errdefer allocator.destroy(eng);
        eng.* = undefined;
        eng.allocator = allocator;
        eng.device = device;
        eng.cfg = cfg;
        eng.vision = null;
        eng.audio = null;
        eng.speech = null;
        eng.speech_h = undefined;
        eng.vcn_ctx = null;
        eng.vcn_pool = null;
        eng.metal_media_ctx = null;
        eng.metal_media_k = null;
        eng.metal_hal_ref = null;
        eng.prof = null;
        eng.spotlight_head = null;
        eng.model_cfg = model_config.defaultsForArch(.lfm3_omni);
        eng.calibration = null;
        eng.d1_groups = .{ .va = 0, .offset = 0, .size = 0 };
        eng.waiting = .empty;
        eng.deltas = .empty;
        eng.next_req_id = 1;
        eng.eos = .{};
        eng.total_prefill_tokens_computed = 0;
        eng.total_decode_steps = 0;
        eng.total_requests_completed = 0;
        eng.total_requests_cancelled = 0;
        eng.total_prefix_hits = 0;
        eng.total_prefix_hit_tokens = 0;
        eng.total_vision_calls = 0;
        eng.total_vcn_decodes = 0;
        eng.total_metal_media_decodes = 0;
        eng.tick = 0;
        const simd_cnt = device.simdCount(0);
        const cu_count: u32 = if (simd_cnt > 0) @max(@as(u32, 1), simd_cnt / 2) else 72;
        eng.mixed_policy = chunk_policy.MixedBatchPolicy.init(.{
            .cu_count = cu_count,
            .tp_world = 1,
            .tile_bm = 64,
            .min_fast_m = 192,
            .init_fast_m = 192,
            .fast_path_max_m = cfg.max_chunk,
            .max_chunk = cfg.max_chunk,
            .target_mixed_itl_ms = 15.0,
        });

        var k = try runner.loadKernels(allocator, io, device, hsaco_dir);
        const is_fitq2 = loader_mod.isFitq2Path(io, pack_path);
        if (is_fitq2 and !k.fitq2.loaded) {
            k.fitq2 = try fitq_loader_common.Fitq2Kernels.load(allocator, io, device, 0, hsaco_dir);
        }
        eng.arena = try arena_mod.VramArena.init(device, 0, estimateArenaVramBytes(cfg), mem_kind);
        errdefer eng.arena.deinit(device);
        var rn_ready = false;
        errdefer if (rn_ready) eng.rn.deinit();
        if (is_fitq2) {
            const dir_path = fitq_loader_common.fitq2DirPath(pack_path);
            if (model_config.loadFromDir(allocator, io, dir_path)) |mc_opt| {
                if (mc_opt) |mc| eng.model_cfg = mc;
            } else |_| {}
            const w = try loader_mod.loadBackboneWeightsFromFitq2(allocator, io, device, &eng.arena, pack_path);
            eng.rn = try runner.Runner.init(allocator, device, q, sig, k, w, &eng.arena, cfg.max_chunk, @intCast(cfg.max_active_seqs));
            rn_ready = true;
            if (kv_pager.isHi2Kv(cfg.kv_mode) and (cfg.is_d1 or eng.model_cfg.is_d1)) return error.UnsupportedHi2KvD1;
            try eng.rn.setKvMode(cfg.kv_mode);
            eng.rn.enforce_zero_eager_decode = cfg.enforce_zero_eager_decode;
            if (cfg.lm_head_i8) try eng.rn.setLmHeadI8(true);
            if (cfg.steer_file) |sf| {
                try eng.rn.attachSteer(io, hsaco_dir, sf, cfg.steer_alpha, cfg.steer_layers, cfg.steer_allow_hook_mismatch);
            }
        } else {
            var pack = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
            defer pack.deinit();
            if (pack.readVerifiedEntryAlloc(allocator, "meta.config_json")) |cfg_bytes| {
                defer allocator.free(cfg_bytes);
                eng.model_cfg = model_config.parseConfigJson(allocator, cfg_bytes) catch model_config.defaultsForArch(.lfm3_omni);
            } else |_| {}
            if (pack.readVerifiedEntryAlloc(allocator, "meta.calibration_json")) |cal_bytes| {
                defer allocator.free(cal_bytes);
                eng.calibration = d1_cal.Calibration.loadFromBytes(allocator, cal_bytes) catch null;
            } else |_| {}
            const w = try loader_mod.loadBackboneWeights(allocator, device, &eng.arena, &pack);
            eng.rn = try runner.Runner.init(allocator, device, q, sig, k, w, &eng.arena, cfg.max_chunk, @intCast(cfg.max_active_seqs));
            rn_ready = true;
            if (kv_pager.isHi2Kv(cfg.kv_mode) and (cfg.is_d1 or eng.model_cfg.is_d1)) return error.UnsupportedHi2KvD1;
            try eng.rn.setKvMode(cfg.kv_mode);
            eng.rn.enforce_zero_eager_decode = cfg.enforce_zero_eager_decode;
            if (cfg.lm_head_i8) try eng.rn.setLmHeadI8(true);
            if (cfg.steer_file) |sf| {
                try eng.rn.attachSteer(io, hsaco_dir, sf, cfg.steer_alpha, cfg.steer_layers, cfg.steer_allow_hook_mismatch);
            }
        }
        if (cfg.spotlight_head_path) |sh_path| {
            eng.spotlight_head = try spotlight_head_mod.SpotlightHead.loadFromFile(allocator, io, sh_path);
        }
        errdefer if (eng.spotlight_head) |*sh| sh.deinit();
        errdefer if (eng.calibration) |*cal| cal.deinit();
        eng.vision = null;
        eng.audio = null;
        eng.speech = null;
        if (try openMultimodalPack(allocator, io, pack_path, is_fitq2, cfg)) |mm_pack_val| {
            var mm_pack = mm_pack_val;
            defer mm_pack.deinit();
            const pack = &mm_pack.pack;
            if (cfg.vision and pack.getEntry("model.vision_tower.patchifier.weight") != null) {
                eng.vision = try vision_mod.Vision.init(allocator, io, device, q, sig, hsaco_dir, &eng.arena, pack, cfg.max_image_patches);
            }
            if (cfg.audio and pack.getEntry("model.audio_encoder.downsample.conv_in.weight") != null) {
                eng.audio = try audio_mod.Audio.init(allocator, io, device, q, sig, hsaco_dir, &eng.arena, pack);
            }
            if (cfg.speech and pack.getEntry("model.depth_decoder.depth_linear.weight") != null and pack.getEntry("audio_tokenizer.decoder.lin.weight") != null) {
                eng.speech = try speech_mod.Speech.init(allocator, io, device, q, sig, hsaco_dir, &eng.arena, pack);
                eng.speech_h = try eng.arena.alloc(C.hidden * 2, 256);
            }
        }
        eng.h = try eng.arena.alloc(@as(usize, cfg.max_chunk) * C.hidden * 2, 256);
        if (cfg.is_d1 or eng.model_cfg.is_d1) {
            eng.d1_groups = try eng.arena.alloc(@as(usize, cfg.max_chunk) * 4, 256);
        }
        eng.ids_scratch = try allocator.alloc(u32, cfg.max_chunk);
        errdefer allocator.free(eng.ids_scratch);
        eng.slots = try allocator.alloc(Slot, cfg.max_active_seqs);
        errdefer allocator.free(eng.slots);
        for (eng.slots) |*sl| {
            sl.* = .{ .state = try runner.SeqState.initForMode(allocator, device, &eng.arena, cfg.max_seq_len, cfg.kv_mode) };
            if (eng.speech != null) sl.fb = try eng.arena.alloc(C.hidden * 2, 256);
            if (eng.vision != null or eng.audio != null) sl.img_emb = try eng.arena.alloc(img_emb_bytes, 256);
            sl.snap = try eng.arena.alloc(snapCap(cfg) * runner.SeqState.conv_bytes, 256);
            sl.kv_copy_descs = try eng.arena.alloc(32 * @sizeOf(abi.Hix2BlitDesc), 64);
            try sl.snap_pos.ensureTotalCapacity(allocator, snapCap(cfg));
        }
        const prof_mode = prof_mod.parseProfModeEnv();
        if (prof_mode != .off) {
            if (prof_mod.ProfSession.init(allocator, device, q, prof_mode)) |p| {
                eng.prof = p;
                eng.syncProfMem();
            } else |_| {}
        }
        return eng;
    }

    pub fn deinit(self: *Lfm3Engine) void {
        if (self.prof) |p| {
            self.syncProfMem();
            p.printSummaryDebug();
            p.deinit(true);
            self.prof = null;
        }
        if (self.spotlight_head) |*sh| sh.deinit();
        self.rn.deinit();
        if (self.vision) |*v| v.deinit();
        if (self.audio) |*a| a.deinit();
        for (self.waiting.items) |wr| {
            self.allocator.free(wr.prompt_tokens);
            self.freeWaitingMedia(wr);
        }
        self.waiting.deinit(self.allocator);
        self.deltas.deinit(self.allocator);
        if (self.vcn_pool) |*p| p.deinit(if (self.vcn_ctx) |*c| c else null, null);
        if (self.vcn_ctx) |*c| c.deinit();
        if (self.metal_media_ctx) |*mc| mc.deinit();
        for (self.slots) |*sl| {
            self.releaseImages(sl);
            sl.keys.deinit(self.allocator);
            sl.history.deinit(self.allocator);
            sl.snap_pos.deinit(self.allocator);
            sl.sp.frames.deinit(self.allocator);
        }
        self.allocator.free(self.slots);
        self.allocator.free(self.ids_scratch);
        if (self.calibration) |*cal| cal.deinit();
        self.arena.deinit(self.device);
        self.allocator.destroy(self);
    }

    fn freeWaitingMedia(self: *Lfm3Engine, wr: Waiting) void {
        for (wr.images) |*im| @constCast(im).deinit();
        self.allocator.free(wr.images);
        self.allocator.free(wr.keys);
        self.allocator.free(wr.runs);
    }

    fn releaseImages(self: *Lfm3Engine, sl: *Slot) void {
        for (sl.images) |*im| im.deinit();
        if (sl.images.len > 0) self.allocator.free(sl.images);
        if (sl.runs.len > 0) self.allocator.free(sl.runs);
        sl.images = &.{};
        sl.runs = &.{};
    }

    pub fn metalMediaAvailable(self: *const Lfm3Engine) bool {
        return self.metal_media_ctx != null and self.metal_media_k != null and self.metal_hal_ref != null;
    }

    /// Hardware JPEG decode (AMD VCN) is attached for this device.
    fn jpegAvailable(self: *const Lfm3Engine) bool {
        return if (self.vcn_ctx) |*vc| vc.probe.hasHardwareJpeg() else false;
    }

    fn hwImageAvailable(self: *const Lfm3Engine) bool {
        return self.jpegAvailable() or self.metalMediaAvailable();
    }

    /// Attach Apple Silicon VideoToolbox + ImageIO + Metal TMU pipeline on macOS Metal devices.
    pub fn attachMetalMedia(self: *Lfm3Engine, io: std.Io, hsaco_dir: []const u8) !void {
        if (self.vision == null) return;
        if (comptime !metal_media.has_metal_media) return;
        if (!metal_media.isEnabled() or self.device.gfxTarget(0) != hal.METAL_GFX_TARGET) return;
        if (self.metal_media_ctx != null) return;
        const mh: *metal_hal.MetalHal = @ptrCast(@alignCast(self.device.ctx));
        const mk = try metal_media.VisionMediaKernels.loadFromDir(self.allocator, io, self.device, hsaco_dir);
        const mc = try metal_media.MediaContext.init(mh);
        self.metal_hal_ref = mh;
        self.metal_media_k = mk;
        self.metal_media_ctx = mc;
    }

    /// Attach the VCN JPEG decoder of the DRM render node `drm_render_minor` (no-op without a vision tower).
    pub fn attachVcn(self: *Lfm3Engine, drm_render_minor: u32) !void {
        if (self.vision == null or drm_render_minor == 0) return; // JPEG decode only feeds the vision tower
        self.vcn_ctx = try vcn.VcnContext.openForRenderMinor(self.allocator, drm_render_minor);
        self.vcn_pool = try vcn_pool_mod.VcnVisionPool.init(self.device, 0);
    }

    const VcnJob = vcn_pool_mod.VcnJob;

    fn submitVcn(self: *Lfm3Engine, slot_idx: usize, jb: []const u8) !VcnJob {
        const vc = if (self.vcn_ctx) |*c| c else return error.UnsupportedImageFormat;
        return self.vcn_pool.?.submitJpeg(vc, self.rn.q, slot_idx, jb);
    }

    fn finishVcn(self: *Lfm3Engine, job: VcnJob) !vision_mod.Vision.Frame {
        const f = try self.vcn_pool.?.finishJpeg(&self.vcn_ctx.?, job);
        return .{ .src = .{ .nv12 = .{ .y_va = f.y_va, .uv_va = f.uv_va, .y_pitch = f.y_pitch, .uv_pitch = f.uv_pitch, .is_gray = f.is_gray } }, .width = f.width, .height = f.height };
    }

    fn markVcnSlotGpuBusy(self: *Lfm3Engine, slot_idx: usize) !void {
        try self.vcn_pool.?.markSlotGpuBusy(self.rn.q, slot_idx);
    }

    fn resolveSurfaceForMetal(self: *Lfm3Engine, img: *const mm.DecodedImage) !struct { surf: metal_media.Surface, owned: bool, hw_dec: bool, width: u32, height: u32 } {
        const mc = &(self.metal_media_ctx.?);
        var surf: metal_media.Surface = undefined;
        var owned: bool = true;
        if (img.hw_surface) |hs| {
            surf = .{ .ptr = hs };
            owned = false;
        } else if (img.jpeg_bytes) |jb| {
            surf = try mc.decodeImage(jb, true);
        } else if (img.hw_image_bytes) |hb| {
            surf = try mc.decodeImage(hb, false);
        } else {
            surf = try mc.surfaceFromRgb(img.rgb, img.width, img.height);
        }
        errdefer if (owned) surf.deinit();
        const si = try surf.info();
        return .{ .surf = surf, .owned = owned, .hw_dec = (si.hw_decoded != 0), .width = si.width, .height = si.height };
    }

    fn encodeImageItemAsync(self: *Lfm3Engine, img: *const mm.DecodedImage, max_pixels: ?u32) !u64 {
        const vis = &self.vision.?;
        if (self.metalMediaAvailable() and (img.hw_surface != null or img.jpeg_bytes != null or img.hw_image_bytes != null or
            (img.second != null and (img.second.?.hw_surface != null or img.second.?.jpeg_bytes != null or img.second.?.hw_image_bytes != null))))
        {
            const mh = self.metal_hal_ref.?;
            const mk = self.metal_media_k.?;
            const fa = try self.resolveSurfaceForMetal(img);
            defer if (fa.owned) fa.surf.deinit();
            if (fa.hw_dec) self.total_metal_media_decodes += 1;
            const grid = if (max_pixels) |mp| blk_g: {
                const cap = d1_engine.cappedImageDims(fa.width, fa.height, mp);
                break :blk_g try prep.smartResize(cap.h, cap.w);
            } else try prep.smartResize(fa.height, fa.width);
            const filter: metal_media.FilterMode = if (fa.width > grid.w * 2 or fa.height > grid.h * 2) .area_3x3 else .bilinear;
            if (img.second) |sec| {
                const fb = try self.resolveSurfaceForMetal(sec);
                defer if (fb.owned) fb.surf.deinit();
                if (fb.hw_dec) self.total_metal_media_decodes += 1;
                return try vis.encodeSurfacePairAsync(mh, mk, fa.surf, fb.surf, grid, filter);
            }
            return try vis.encodeSurfaceAsync(mh, mk, fa.surf, grid, filter);
        }
        const grid = if (max_pixels) |mp| blk_g: {
            const cap = d1_engine.cappedImageDims(img.width, img.height, mp);
            break :blk_g try prep.smartResize(cap.h, cap.w);
        } else try prep.smartResize(img.height, img.width);
        if (img.second) |sec| {
            var ja: ?VcnJob = if (img.jpeg_bytes) |jb| self.submitVcn(0, jb) catch |err| blk: {
                std.log.warn("vcn: LFM3 pair[0] JPEG submit failed ({s}); retrying on CPU", .{@errorName(err)});
                break :blk null;
            } else null;
            var jb_job: ?VcnJob = if (sec.jpeg_bytes) |jb2| self.submitVcn(1, jb2) catch |err| blk: {
                std.log.warn("vcn: LFM3 pair[1] JPEG submit failed ({s}); retrying on CPU", .{@errorName(err)});
                break :blk null;
            } else null;
            var cpu_a: ?mm.DecodedImage = null;
            defer if (cpu_a) |*d| d.deinit();
            var cpu_b: ?mm.DecodedImage = null;
            defer if (cpu_b) |*d| d.deinit();
            const fa: vision_mod.Vision.Frame = if (ja) |j| self.finishVcn(j) catch |err| blk: {
                std.log.warn("vcn: LFM3 pair[0] JPEG finish failed ({s}); retrying on CPU", .{@errorName(err)});
                ja = null;
                cpu_a = try mm.decodeBaselineJpegRgb(self.allocator, img.jpeg_bytes.?);
                break :blk .{ .src = .{ .rgb = cpu_a.?.rgb }, .width = cpu_a.?.width, .height = cpu_a.?.height };
            } else if (img.jpeg_bytes) |jb| blk: {
                cpu_a = try mm.decodeBaselineJpegRgb(self.allocator, jb);
                break :blk .{ .src = .{ .rgb = cpu_a.?.rgb }, .width = cpu_a.?.width, .height = cpu_a.?.height };
            } else .{ .src = .{ .rgb = img.rgb }, .width = img.width, .height = img.height };
            const fb: vision_mod.Vision.Frame = if (jb_job) |j| self.finishVcn(j) catch |err| blk: {
                std.log.warn("vcn: LFM3 pair[1] JPEG finish failed ({s}); retrying on CPU", .{@errorName(err)});
                jb_job = null;
                cpu_b = try mm.decodeBaselineJpegRgb(self.allocator, sec.jpeg_bytes.?);
                break :blk .{ .src = .{ .rgb = cpu_b.?.rgb }, .width = cpu_b.?.width, .height = cpu_b.?.height };
            } else if (sec.jpeg_bytes) |jb2| blk: {
                cpu_b = try mm.decodeBaselineJpegRgb(self.allocator, jb2);
                break :blk .{ .src = .{ .rgb = cpu_b.?.rgb }, .width = cpu_b.?.width, .height = cpu_b.?.height };
            } else .{ .src = .{ .rgb = sec.rgb }, .width = sec.width, .height = sec.height };
            const va = try vis.encodePairDualAsync(fa, fb, grid);
            if (ja != null) {
                try self.markVcnSlotGpuBusy(0);
                self.total_vcn_decodes += 1;
            }
            if (jb_job != null) {
                try self.markVcnSlotGpuBusy(1);
                self.total_vcn_decodes += 1;
            }
            return va;
        }
        if (img.jpeg_bytes) |jb| {
            const pool_opt: ?*vcn_pool_mod.VcnVisionPool = if (self.vcn_pool != null) &(self.vcn_pool.?) else null;
            const vctx_opt: ?*vcn.VcnContext = if (self.vcn_ctx != null) &(self.vcn_ctx.?) else null;
            var dec = try vcn_pool_mod.decodeJpegWithCpuFallback(self.allocator, pool_opt, vctx_opt, self.rn.q, 0, jb);
            defer dec.deinit();
            switch (dec) {
                .nv12 => |f| {
                    const slot_sig = pool_opt.?.slotDoneSignal(0);
                    const va = try vis.encodeImageAsyncWithSig(.{ .nv12 = .{ .y_va = f.y_va, .uv_va = f.uv_va, .y_pitch = f.y_pitch, .uv_pitch = f.uv_pitch, .is_gray = f.is_gray } }, f.width, f.height, grid, slot_sig);
                    pool_opt.?.noteSlotGpuSubmitted(0);
                    self.total_vcn_decodes += 1;
                    return va;
                },
                .rgb => |rgb_img| return try vis.encodeImageAsync(.{ .rgb = rgb_img.rgb }, rgb_img.width, rgb_img.height, grid),
            }
        }
        return try vis.encodeImageAsync(.{ .rgb = img.rgb }, img.width, img.height, grid);
    }

    /// Encode image `run.img` into the slot's embedding buffer (once).
    fn encodeRun(self: *Lfm3Engine, sl: *Slot, run: *Run) !void {
        const img = &sl.images[run.img];
        if (run.audio and img.is_seg) {
            // soundtrack of a video: one encode of the whole clip, then every segment run takes its slice
            const owner = img.audio_owner;
            const out_va = try self.audio.?.encodeAsync(self.allocator, sl.images[owner].audio_f32.?);
            for (sl.runs) |*r| {
                const ri = &sl.images[r.img];
                if (!r.audio or !ri.is_seg or ri.audio_owner != owner or r.encoded) continue;
                try self.copyBytes(sl.img_emb.va + @as(u64, r.emb_off) * audio_mod.out_dim * 2, out_va + @as(u64, ri.audio_start) * audio_mod.out_dim * 2, @as(usize, r.len) * audio_mod.out_dim * 2);
                r.encoded = true;
            }
            return;
        }
        if (run.audio) {
            const out_va = try self.audio.?.encodeAsync(self.allocator, img.audio_f32.?);
            try self.copyBytes(sl.img_emb.va + @as(u64, run.emb_off) * audio_mod.out_dim * 2, out_va, @as(usize, run.len) * audio_mod.out_dim * 2);
            run.encoded = true;
            return;
        }
        const out_va = try self.encodeImageItemAsync(img, null);
        self.total_vision_calls += 1;
        try self.copyBytes(sl.img_emb.va + @as(u64, run.emb_off) * vision_mod.out_dim * 2, out_va, @as(usize, run.len) * vision_mod.out_dim * 2);
        run.encoded = true;
    }

    /// Overwrite the rows of `h_base_va` (positions `start_pos..start_pos+m`) that are image placeholders with embeddings.
    fn spliceImages(self: *Lfm3Engine, sl: *Slot, start_pos: u32, m: u32, h_base_va: u64) !void {
        const row_bytes: u64 = vision_mod.out_dim * 2;
        for (sl.runs) |*run| {
            const lo = @max(run.start, start_pos);
            const hi = @min(run.start + run.len, start_pos + m);
            if (lo >= hi) continue;
            if (!run.encoded) try self.encodeRun(sl, run);
            try self.copyBytes(h_base_va + @as(u64, lo - start_pos) * row_bytes, sl.img_emb.va + (@as(u64, run.emb_off) + (lo - run.start)) * row_bytes, @as(usize, hi - lo) * row_bytes);
        }
    }

    pub fn setEosTokens(self: *Lfm3Engine, ids: []const u32) void {
        self.eos.set(ids);
    }

    fn imageCacheHash(img: *const mm.DecodedImage, fallback_nonce: u64, salt: u64) u64 {
        const dims = (@as(u64, img.width) << 32) | img.height;
        const seed = salt ^ dims;
        if (img.jpeg_bytes) |jb| return std.hash.Wyhash.hash(seed, jb);
        if (img.hw_image_bytes) |hb| return std.hash.Wyhash.hash(seed, hb);
        if (img.rgb.len > 0) return std.hash.Wyhash.hash(seed, img.rgb);
        if (img.content_hash != 0) return std.hash.Wyhash.hash(seed, std.mem.asBytes(&img.content_hash));
        return std.hash.Wyhash.hash(seed ^ 0x4E4F4E43, std.mem.asBytes(&fallback_nonce));
    }

    pub fn enqueue(
        self: *Lfm3Engine,
        prompt_tokens: []const u32,
        images: []mm.DecodedImage,
        sampling: api.SamplingParams,
        eos_token_id: ?u32,
    ) !u64 {
        // io_uring_http frees `images` ONLY on enqueue error; on success this engine owns them.
        if (prompt_tokens.len == 0 or prompt_tokens.len >= self.cfg.max_seq_len) return error.InvalidPromptLength;
        if (sampling.speech != 0 and self.speech == null) return error.UnsupportedMediaType;
        for (prompt_tokens) |t| if (t >= C.vocab_size) return error.InvalidToken;
        const keys = try self.allocator.dupe(u32, prompt_tokens);
        errdefer self.allocator.free(keys);
        var runs = std.ArrayList(Run).empty;
        errdefer runs.deinit(self.allocator);
        var total_img_tokens: u32 = 0;
        var i: usize = 0;
        while (i < prompt_tokens.len) {
            const tid = prompt_tokens[i];
            if (tid != image_token_id and tid != audio_token_id) {
                i += 1;
                continue;
            }
            const is_audio = tid == audio_token_id;
            var j = i;
            while (j < prompt_tokens.len and prompt_tokens[j] == tid) j += 1;
            const k = runs.items.len;
            if (k >= images.len) return error.ImageCountMismatch;
            const img = &images[k];
            if (is_audio and img.is_seg) {
                if (self.audio == null) return error.VisionNotAvailable;
                if (img.audio_owner >= images.len or images[img.audio_owner].audio_f32 == null) return error.ImageCountMismatch;
            } else if (is_audio != (img.audio_f32 != null)) return error.ImageCountMismatch;
            var h0: u64 = undefined;
            if (is_audio and img.is_seg) {
                const pcm = images[img.audio_owner].audio_f32.?;
                if (pcm.len > audio_mod.max_samples) return error.AudioTooLong;
                if (img.audio_tokens != j - i or img.audio_start + img.audio_tokens > audio_mod.tokenCount(pcm.len)) return error.ImageTokenCountMismatch;
                h0 = std.hash.Wyhash.hash(0xA0D10 ^ @as(u64, img.audio_start), std.mem.sliceAsBytes(pcm));
            } else if (is_audio) {
                if (self.audio == null) return error.VisionNotAvailable;
                const pcm = img.audio_f32.?;
                if (pcm.len > audio_mod.max_samples) return error.AudioTooLong;
                if (audio_mod.tokenCount(pcm.len) != j - i) return error.ImageTokenCountMismatch;
                h0 = std.hash.Wyhash.hash(0xA0D10, std.mem.sliceAsBytes(pcm));
            } else {
                if (self.vision == null) return error.VisionNotAvailable;
                if (img.rgb.len == 0 and img.hw_surface == null and !((img.jpeg_bytes != null or img.hw_image_bytes != null) and self.hwImageAvailable())) return error.UnsupportedImageFormat;
                if (prep.tokenCount(img.width, img.height) != j - i) return error.ImageTokenCountMismatch;
                if (prep.smartResize(img.height, img.width) catch null == null) return error.InvalidImageAspect;
                h0 = imageCacheHash(img, self.next_req_id ^ @as(u64, k), 0x4D4D3031);
                if (img.second) |sec| {
                    if (sec.rgb.len == 0 and sec.hw_surface == null and !((sec.jpeg_bytes != null or sec.hw_image_bytes != null) and self.hwImageAvailable())) return error.UnsupportedImageFormat;
                    h0 = imageCacheHash(sec, self.next_req_id ^ @as(u64, k), h0 ^ 0x71DE0);
                }
            }
            if (total_img_tokens + (j - i) > max_image_tokens) return error.TooManyImageTokens;
            for (0..j - i) |t| keys[i + t] = 0x8000_0000 | @as(u32, @truncate(std.hash.Wyhash.hash(h0, std.mem.asBytes(&@as(u64, t))) & 0x7fff_ffff));
            try runs.append(self.allocator, .{ .start = @intCast(i), .len = @intCast(j - i), .img = @intCast(k), .emb_off = total_img_tokens, .audio = is_audio });
            total_img_tokens += @intCast(j - i);
            i = j;
        }
        if (runs.items.len != images.len) return error.ImageCountMismatch;
        const copy = try self.allocator.dupe(u32, prompt_tokens);
        errdefer self.allocator.free(copy);
        const run_slice = try runs.toOwnedSlice(self.allocator);
        errdefer self.allocator.free(run_slice);
        const req_id = self.next_req_id;
        self.next_req_id += 1;
        try self.waiting.append(self.allocator, .{ .req_id = req_id, .prompt_tokens = copy, .keys = keys, .images = images, .runs = run_slice, .sampling = sampling, .eos_token_id = eos_token_id });
        prof_mod.usdtProbe2("hix2", "req_enqueue", req_id, copy.len);
        if (self.prof) |p| p.onEnqueue(req_id, copy.len);
        return req_id;
    }

    pub fn cancelRequest(self: *Lfm3Engine, req_id: u64) bool {
        for (self.waiting.items, 0..) |wr, i| {
            if (wr.req_id == req_id) {
                self.allocator.free(wr.prompt_tokens);
                self.freeWaitingMedia(wr);
                _ = self.waiting.orderedRemove(i);
                self.total_requests_cancelled += 1;
                prof_mod.usdtProbe2("hix2", "req_cancel", req_id, 0);
                if (self.prof) |p| p.onCancel(req_id);
                return true;
            }
        }
        for (self.slots) |*sl| {
            if (sl.in_use and sl.req_id == req_id) {
                self.deltas.append(self.allocator, .{
                    .req_id = req_id,
                    .token_id = 0,
                    .finished = true,
                    .finish_reason = "cancelled",
                    .prompt_tokens = sl.prompt_len,
                    .completion_tokens = sl.generated_count,
                    .cached_prompt_tokens = sl.cached_prompt_tokens,
                }) catch {};
                sl.in_use = false;
                self.releaseImages(sl);
                self.total_requests_cancelled += 1;
                prof_mod.usdtProbe2("hix2", "req_cancel", req_id, 0);
                if (self.prof) |p| p.onCancel(req_id);
                return true;
            }
        }
        return false;
    }

    fn commonPrefix(a: []const u32, b: []const u32) usize {
        const n = @min(a.len, b.len);
        var i: usize = 0;
        while (i < n and a[i] == b[i]) i += 1;
        return i;
    }

    const Hit = struct { src: ?*Slot = null, pos: u32 = 0, snap_idx: usize = 0 };

    /// Longest snapshot position, over all slots, inside the prompt's common prefix with that slot's tokens. Never
    /// the whole prompt: at least one token must be prefilled to get logits.
    fn effectiveSteerCacheSalt(self: *const Lfm3Engine, req_alpha: ?f32) u128 {
        const st = if (self.rn.steer) |*s| s else return 0;
        return st.rt.cacheSalt(req_alpha, null);
    }

    fn swaKvIntactForSnapshot(slot_tokens: usize, snap_pos: u32) bool {
        const swa_cap: usize = runner.SeqState.swa_ring_pages * runner.page_size;
        if (slot_tokens <= swa_cap or snap_pos == 0) return true;
        const earliest_needed: usize = snap_pos -| C.sliding_window;
        const earliest_page: usize = earliest_needed / runner.page_size;
        const last_written_page: usize = (slot_tokens - 1) / runner.page_size;
        return last_written_page < earliest_page + runner.SeqState.swa_ring_pages;
    }

    fn findHit(self: *Lfm3Engine, prompt: []const u32, steer_salt: u128) Hit {
        var best = Hit{};
        for (self.slots) |*s| {
            if (s.snap_pos.items.len == 0 or s.steer_cache_salt != steer_salt) continue;
            const n = commonPrefix(s.keys.items, prompt);
            for (s.snap_pos.items, 0..) |sp, i| {
                if (sp <= n and sp < prompt.len and sp > best.pos and swaKvIntactForSnapshot(s.processed_pos, sp)) {
                    best = .{ .src = s, .pos = sp, .snap_idx = i };
                }
            }
        }
        return best;
    }

    /// Idle slot to evict: never-used first, then least recently used. `skip` is kept unless it is the only one.
    fn pickIdle(self: *Lfm3Engine, skip: ?*Slot) ?*Slot {
        var best: ?*Slot = null;
        var best_key: u64 = std.math.maxInt(u64);
        for (self.slots) |*s| {
            if (s.in_use or s == skip) continue;
            const key: u64 = if (s.snap_pos.items.len == 0) 0 else s.last_used;
            if (key < best_key) {
                best = s;
                best_key = key;
            }
        }
        return best;
    }

    fn copyBytes(self: *Lfm3Engine, dst: u64, src: u64, n: usize) !void {
        try self.device.submitCopyAsync(self.rn.q, dst, src, n, null);
    }

    /// Copy K/V of the first `tokens` positions from `src` into `dst` (every attention layer) + optional conv snap/restore
    /// in a single batched blit without syncing.
    fn copyKvPrefix(self: *Lfm3Engine, dst_sl: *const Slot, src_sl: *const Slot, tokens: u32, snap_k: usize, snap_idx: usize) !void {
        const dst = &dst_sl.state;
        const src = &src_sl.state;
        const n_full_k = runner.SeqState.kvPrefixBytesK(tokens, self.cfg.kv_mode);
        const n_full_v = runner.SeqState.kvPrefixBytesV(tokens, self.cfg.kv_mode);
        const swa_cap: u32 = @intCast(runner.SeqState.swa_ring_pages * runner.page_size);
        const swa_toks = @min(tokens, swa_cap);
        const n_swa_k = runner.SeqState.kvPrefixBytesK(swa_toks, self.cfg.kv_mode);
        const n_swa_v = runner.SeqState.kvPrefixBytesV(swa_toks, self.cfg.kv_mode);
        var descs: [32]abi.Hix2BlitDesc = undefined;
        var nd: usize = 0;
        for (0..C.layers) |li| {
            if (src.k_cache[li] == 0) continue;
            const nk = if (C.kinds[li] == .sliding_attn) n_swa_k else n_full_k;
            const nv = if (C.kinds[li] == .sliding_attn) n_swa_v else n_full_v;
            descs[nd] = .{ .dst_va = dst.k_cache[li], .src_va = src.k_cache[li], .nbytes = nk, .flags = 0 };
            nd += 1;
            descs[nd] = .{ .dst_va = dst.v_cache[li], .src_va = src.v_cache[li], .nbytes = nv, .flags = 0 };
            nd += 1;
        }
        if (src.rkv_side_all.size > 0) {
            descs[nd] = .{ .dst_va = dst.rkv_side_all.va, .src_va = src.rkv_side_all.va, .nbytes = src.rkv_side_all.size, .flags = 0 };
            nd += 1;
        }
        if (snap_k > 0) {
            descs[nd] = .{ .dst_va = dst_sl.snap.va, .src_va = src_sl.snap.va, .nbytes = snap_k * runner.SeqState.conv_bytes, .flags = 0 };
            nd += 1;
        }
        descs[nd] = .{
            .dst_va = dst.conv_all.va,
            .src_va = src_sl.snap.va + snap_idx * runner.SeqState.conv_bytes,
            .nbytes = runner.SeqState.conv_bytes,
            .flags = 0,
        };
        nd += 1;
        try self.device.copyH2D(self.arena.buf, dst_sl.kv_copy_descs.offset, std.mem.sliceAsBytes(descs[0..nd]));
        try self.device.submitCopyBatchAsync(self.rn.q, dst_sl.kv_copy_descs.va, 0, @intCast(nd), null);
    }

    /// Record the slot's current conv rings as the snapshot for token position `pos`.
    fn snapshot(self: *Lfm3Engine, sl: *Slot, pos: usize) !void {
        const last: ?u32 = if (sl.snap_pos.items.len > 0) sl.snap_pos.items[sl.snap_pos.items.len - 1] else null;
        if (last != null and last.? >= pos) return;
        if (sl.snap_pos.items.len >= snapCap(self.cfg)) return;
        try self.copyBytes(sl.snap.va + sl.snap_pos.items.len * runner.SeqState.conv_bytes, sl.state.conv_all.va, runner.SeqState.conv_bytes);
        sl.snap_pos.appendAssumeCapacity(@intCast(pos));
    }

    /// Snapshot all contiguous ShortConv rings (`SeqState.conv_bytes`) from `st.conv_all` into `dst_va` for SoloSpec rollback.
    pub fn snapshotConvAll(self: *Lfm3Engine, dst_va: u64, st: *const runner.SeqState) !void {
        try self.copyBytes(dst_va, st.conv_all.va, runner.SeqState.conv_bytes);
    }

    /// Restore all contiguous ShortConv rings (`SeqState.conv_bytes`) into `st.conv_all` from `src_va`.
    pub fn restoreConvAll(self: *Lfm3Engine, st: *const runner.SeqState, src_va: u64) !void {
        try self.copyBytes(st.conv_all.va, src_va, runner.SeqState.conv_bytes);
    }

    /// Commit `kept_rows` accepted tokens from a staged per-conv-layer `bcx` buffer into `st.conv_all`.
    pub fn commitConvAllFromBcx(
        self: *Lfm3Engine,
        st: *const runner.SeqState,
        bcx_stage_va: u64,
        stride_rows: u32,
        kept_rows: u32,
    ) !void {
        try self.rn.commitConvAllFromBcx(st, bcx_stage_va, stride_rows, kept_rows);
    }

    fn admitWaiting(self: *Lfm3Engine) !void {
        while (self.waiting.items.len > 0) {
            const wr0 = self.waiting.items[0];
            const wr_salt = self.effectiveSteerCacheSalt(wr0.sampling.steer_alpha);
            const hit = self.findHit(wr0.keys, wr_salt);
            var tgt: ?*Slot = self.pickIdle(hit.src);
            if (tgt == null and hit.src != null and !hit.src.?.in_use) tgt = hit.src;
            const sl = tgt orelse break;
            const wr = self.waiting.orderedRemove(0);
            defer self.allocator.free(wr.prompt_tokens);
            defer self.allocator.free(wr.keys);
            self.releaseImages(sl);
            sl.images = wr.images;
            sl.runs = wr.runs;
            if (hit.src) |src| {
                if (src != sl) {
                    const k = hit.snap_idx + 1;
                    try self.copyKvPrefix(sl, src, hit.pos, k, hit.snap_idx);
                    sl.snap_pos.clearRetainingCapacity();
                    sl.snap_pos.appendSliceAssumeCapacity(src.snap_pos.items[0..k]);
                } else {
                    sl.snap_pos.shrinkRetainingCapacity(hit.snap_idx + 1);
                    try self.copyBytes(sl.state.conv_all.va, sl.snap.va + hit.snap_idx * runner.SeqState.conv_bytes, runner.SeqState.conv_bytes);
                }
                self.total_prefix_hits += 1;
                self.total_prefix_hit_tokens += hit.pos;
            } else {
                try sl.state.reset(self.allocator, self.device, &self.arena);
                sl.snap_pos.clearRetainingCapacity();
            }
            sl.history.clearRetainingCapacity();
            try sl.history.appendSlice(self.allocator, wr.prompt_tokens);
            sl.keys.clearRetainingCapacity();
            try sl.keys.appendSlice(self.allocator, wr.keys);
            sl.in_use = true;
            sl.req_id = wr.req_id;
            sl.sampling = wr.sampling;
            sl.steer_cache_salt = wr_salt;
            sl.eos_token_id = wr.eos_token_id;
            sl.prompt_len = wr.prompt_tokens.len;
            sl.processed_pos = hit.pos;
            sl.cached_prompt_tokens = if (hit.src != null) hit.pos else 0;
            sl.generated_count = 0;
            sl.fb_pending = false;
            sl.sp.frames.clearRetainingCapacity();
            sl.sp = .{ .frames = sl.sp.frames, .rng = std.Random.DefaultPrng.init(wr.sampling.seed ^ 0x5EEC_4A11) };
            if (wr.sampling.speech != 0) {
                const marker = wr.prompt_tokens[wr.prompt_tokens.len - 1];
                if (marker == audio_start_id) sl.sp.mode = .audio else if (marker == mixed_start_id) sl.sp.mode = .inter;
            }
            self.tick += 1;
            sl.last_used = self.tick;
            prof_mod.usdtProbe2("hix2", "req_admit", sl.req_id, sl.cached_prompt_tokens);
            if (self.prof) |p| {
                p.onAdmit(sl.req_id, sl.cached_prompt_tokens);
                p.onReqContext(sl.req_id, sl.prompt_len, sl.snap_pos.items.len);
            }
        }
    }

    fn slotIsSpeaking(sl: *const Slot) bool {
        return sl.sampling.speech != 0 and (sl.sp.mode == .audio or (sl.sp.mode == .inter and sl.sp.speaking));
    }

    fn uniform(sl: *const Slot) f32 {
        return if (sl.sampling.temperature > 0.0) util.sampling.randU01FromSeed(sl.sampling.seed, sl.generated_count) else 0.0;
    }

    /// Prefill `toks` of `sl` at `start_pos`; returns the sampled next token when `want_tok`.
    fn prefillChunk(self: *Lfm3Engine, sl: *Slot, toks: []const u32, start_pos: u32, want_tok: bool) !u32 {
        const m: u32 = @intCast(toks.len);
        try self.rn.embed(&self.arena, toks, self.h.va);
        if (sl.runs.len > 0) try self.spliceImages(sl, start_pos, m, self.h.va);
        const ref = [_]runner.SeqRef{.{ .st = &sl.state, .start_pos = start_pos, .rows = m, .is_decode = false, .steer_alpha = sl.sampling.steer_alpha }};
        if (!want_tok) {
            try self.rn.forwardBatch(&ref, self.h.va, null);
            return 0;
        }
        try self.rn.forwardBatchAsync(&ref, self.h.va, null);
        if (slotIsSpeaking(sl)) return 0;
        var out: [1]u32 = undefined;
        try self.rn.sampleRows(self.h.va + @as(u64, m - 1) * C.hidden * 2, &.{sl.sampling}, &.{uniform(sl)}, &out);
        return out[0];
    }

    fn computePrefillChunkLen(sl: *const Slot, max_tokens_cap: usize) usize {
        var chunk_len = @min(max_tokens_cap, sl.prompt_len - sl.processed_pos);
        // End a chunk at the end of an image so a snapshot exists right after it: a later prompt that shares the
        // image can then skip both its prefill and its vision encode.
        for (sl.runs) |run| {
            const end: usize = run.start + run.len;
            if (end > sl.processed_pos and end < sl.processed_pos + chunk_len) chunk_len = end - sl.processed_pos;
        }
        return chunk_len;
    }

    fn finishPrefillChunk(self: *Lfm3Engine, sl: *Slot, chunk_len: usize, is_last: bool, tok: u32, last_row_va: u64) !void {
        sl.processed_pos += chunk_len;
        self.total_prefill_tokens_computed += chunk_len;
        try self.snapshot(sl, sl.processed_pos);
        if (!is_last) return;
        if (sl.sampling.max_tokens == 0) {
            try self.deltas.append(self.allocator, .{
                .req_id = sl.req_id,
                .token_id = 0,
                .finished = true,
                .finish_reason = "length",
                .prompt_tokens = sl.prompt_len,
                .completion_tokens = 0,
                .cached_prompt_tokens = sl.cached_prompt_tokens,
            });
            sl.in_use = false;
            self.releaseImages(sl);
            self.total_requests_completed += 1;
        } else if (sl.sampling.speech != 0) {
            try self.advance(sl, tok, last_row_va);
        } else {
            try self.record(sl, tok);
        }
    }

    /// One decode token for every slot in `batch`, optionally fused with one prefill slot chunk `pf_opt`.
    fn runDecodeAndOptionalPrefill(self: *Lfm3Engine, batch: []const *Slot, pf_opt: ?*Slot, need_sync_after: bool) !void {
        const n = batch.len;
        var refs: [max_batch_slots + 1]runner.SeqRef = undefined;
        var sps: [max_batch_slots + 1]api.SamplingParams = undefined;
        var us: [max_batch_slots + 1]f32 = undefined;
        var out: [max_batch_slots + 1]u32 = @splat(0);
        var all_speaking = true;

        for (batch, 0..) |sl, i| {
            self.ids_scratch[i] = sl.history.items[sl.history.items.len - 1];
            refs[i] = .{ .st = &sl.state, .start_pos = @intCast(sl.processed_pos), .rows = 1, .steer_alpha = sl.sampling.steer_alpha };
            sps[i] = sl.sampling;
            us[i] = uniform(sl);
            if (!slotIsSpeaking(sl)) all_speaking = false;
        }

        var pf_chunk: usize = 0;
        var pf_is_last = false;
        var pf_want_tok = false;
        var pf_tok: u32 = 0;
        var total_rows: usize = n;
        var n_refs: usize = n;

        const ts0 = util.common.nowNs();
        if (pf_opt == null and !all_speaking and self.rn.canMegaDecode(n)) {
            var embed_mask: u32 = 0;
            for (batch, 0..) |sl, i| {
                if (sl.fb_pending) {
                    try self.copyBytes(self.h.va + @as(u64, i) * C.hidden * 2, sl.fb.va, C.hidden * 2);
                    sl.fb_pending = false;
                } else {
                    embed_mask |= (@as(u32, 1) << @intCast(i));
                }
            }
            try self.rn.decodeMegaStep(refs[0..n], self.h.va, self.ids_scratch[0..n], embed_mask, sps[0..n], us[0..n], out[0..n]);
        } else if (self.rn.enforce_zero_eager_decode and pf_opt != null and n > 0) {
            const pf = pf_opt.?;
            const avail: usize = self.mixed_policy.prefillBudget(n);
            pf_chunk = computePrefillChunkLen(pf, avail);
            pf_is_last = pf.processed_pos + pf_chunk == pf.prompt_len;
            pf_want_tok = pf_is_last and pf.sampling.max_tokens > 0;
            const pf_toks = pf.history.items[pf.processed_pos..][0..pf_chunk];
            refs[n] = .{ .st = &pf.state, .start_pos = @intCast(pf.processed_pos), .rows = @intCast(pf_chunk), .is_decode = false, .steer_alpha = pf.sampling.steer_alpha };
            const pf_h_va = self.h.va + @as(u64, n) * C.hidden * 2;
            const pf_sample_cpu = pf_want_tok and !slotIsSpeaking(pf);

            if (!all_speaking and self.rn.canMegaDecode(n)) {
                var embed_mask: u32 = 0;
                for (batch, 0..) |sl, i| {
                    if (sl.fb_pending) {
                        try self.copyBytes(self.h.va + @as(u64, i) * C.hidden * 2, sl.fb.va, C.hidden * 2);
                        sl.fb_pending = false;
                    } else {
                        embed_mask |= (@as(u32, 1) << @intCast(i));
                    }
                }
                try self.rn.decodeMegaStep(refs[0..n], self.h.va, self.ids_scratch[0..n], embed_mask, sps[0..n], us[0..n], out[0..n]);
                try self.rn.embed(&self.arena, pf_toks, pf_h_va);
                if (pf.runs.len > 0) {
                    try self.spliceImages(pf, @intCast(pf.processed_pos), @intCast(pf_chunk), pf_h_va);
                }
                try self.rn.forwardBatchAsync(refs[n .. n + 1], pf_h_va, null);
                if (pf_sample_cpu) {
                    var pf_out: [1]u32 = undefined;
                    const pf_last_va = pf_h_va + @as(u64, pf_chunk - 1) * C.hidden * 2;
                    try self.rn.sampleRows(pf_last_va, &.{pf.sampling}, &.{uniform(pf)}, &pf_out);
                    pf_tok = pf_out[0];
                } else if (need_sync_after) {
                    try self.rn.sync();
                }
            } else {
                @memcpy(self.ids_scratch[n .. n + pf_chunk], pf_toks);
                total_rows += pf_chunk;
                try self.rn.embed(&self.arena, self.ids_scratch[0..total_rows], self.h.va);
                for (batch, 0..) |sl, i| {
                    if (!sl.fb_pending) continue;
                    try self.copyBytes(self.h.va + @as(u64, i) * C.hidden * 2, sl.fb.va, C.hidden * 2);
                    sl.fb_pending = false;
                }
                if (pf.runs.len > 0) {
                    try self.spliceImages(pf, @intCast(pf.processed_pos), @intCast(pf_chunk), pf_h_va);
                }
                try self.rn.forwardBatchAsync(refs[0..n], self.h.va, null);
                if (!all_speaking) {
                    try self.rn.sampleDecodeRows(self.h.va, sps[0..n], us[0..n], out[0..n]);
                } else {
                    try self.rn.sync();
                }
                try self.rn.forwardBatchAsync(refs[n .. n + 1], pf_h_va, null);
                if (pf_sample_cpu) {
                    var pf_out: [1]u32 = undefined;
                    const pf_last_va = pf_h_va + @as(u64, pf_chunk - 1) * C.hidden * 2;
                    try self.rn.sampleRows(pf_last_va, &.{pf.sampling}, &.{uniform(pf)}, &pf_out);
                    pf_tok = pf_out[0];
                } else if (need_sync_after) {
                    try self.rn.sync();
                }
            }
        } else {
            if (pf_opt) |pf| {
                const avail: usize = self.mixed_policy.prefillBudget(n);
                pf_chunk = computePrefillChunkLen(pf, avail);
                pf_is_last = pf.processed_pos + pf_chunk == pf.prompt_len;
                pf_want_tok = pf_is_last and pf.sampling.max_tokens > 0;
                const pf_toks = pf.history.items[pf.processed_pos..][0..pf_chunk];
                @memcpy(self.ids_scratch[n .. n + pf_chunk], pf_toks);
                refs[n] = .{ .st = &pf.state, .start_pos = @intCast(pf.processed_pos), .rows = @intCast(pf_chunk), .is_decode = false, .steer_alpha = pf.sampling.steer_alpha };
                sps[n] = pf.sampling;
                us[n] = uniform(pf);
                total_rows += pf_chunk;
                n_refs += 1;
            }

            try self.rn.embed(&self.arena, self.ids_scratch[0..total_rows], self.h.va);
            for (batch, 0..) |sl, i| {
                if (!sl.fb_pending) continue;
                try self.copyBytes(self.h.va + @as(u64, i) * C.hidden * 2, sl.fb.va, C.hidden * 2);
                sl.fb_pending = false;
            }
            if (pf_opt) |pf| {
                if (pf.runs.len > 0) {
                    try self.spliceImages(pf, @intCast(pf.processed_pos), @intCast(pf_chunk), self.h.va + @as(u64, n) * C.hidden * 2);
                }
            }

            try self.rn.forwardBatchAsync(refs[0..n_refs], self.h.va, null);

            var synced = false;
            const pf_sample_cpu = if (pf_opt) |pf| pf_want_tok and !slotIsSpeaking(pf) else false;
            const fuse_pf_sample = !all_speaking and pf_sample_cpu and pf_chunk == 1 and (n + 1 <= self.rn.max_batch);
            if (!all_speaking) {
                if (fuse_pf_sample) {
                    try self.rn.sampleRows(self.h.va, sps[0 .. n + 1], us[0 .. n + 1], out[0 .. n + 1]);
                    pf_tok = out[n];
                    synced = true;
                } else if (pf_opt == null) {
                    try self.rn.sampleDecodeRows(self.h.va, sps[0..n], us[0..n], out[0..n]);
                    synced = true;
                } else {
                    try self.rn.sampleRows(self.h.va, sps[0..n], us[0..n], out[0..n]);
                    synced = true;
                }
            }
            if (pf_sample_cpu and !fuse_pf_sample) {
                var pf_out: [1]u32 = undefined;
                const pf_last_va = self.h.va + @as(u64, n + pf_chunk - 1) * C.hidden * 2;
                try self.rn.sampleRows(pf_last_va, &.{pf_opt.?.sampling}, &.{uniform(pf_opt.?)}, &pf_out);
                pf_tok = pf_out[0];
                synced = true;
            }
            if (need_sync_after and !synced) {
                try self.rn.sync();
            }
        }
        const ts1 = util.common.nowNs();
        const step_ns: i128 = @as(i128, ts1) - @as(i128, ts0);
        if (step_ns > 0) {
            self.mixed_policy.observeStep(n, pf_chunk, @as(f64, @floatFromInt(step_ns)) / 1.0e6);
        }

        if (pf_opt) |pf| {
            const pf_last_va = self.h.va + @as(u64, n + pf_chunk - 1) * C.hidden * 2;
            try self.finishPrefillChunk(pf, pf_chunk, pf_is_last, pf_tok, pf_last_va);
        }
        for (batch, 0..) |sl, i| {
            sl.processed_pos += 1;
            self.total_decode_steps += 1;
            if (sl.sampling.speech != 0) {
                try self.advance(sl, out[i], self.h.va + @as(u64, i) * C.hidden * 2);
            } else try self.record(sl, out[i]);
        }
    }

    pub fn step(self: *Lfm3Engine) !bool {
        try self.admitWaiting();
        // Slots already decoding at the start of the step join one batched decode; the rest prefill a chunk.
        var batch: [max_batch_slots]*Slot = undefined;
        var nb: usize = 0;
        var pf_slots: [max_batch_slots]*Slot = undefined;
        var npf: usize = 0;
        for (self.slots) |*sl| {
            if (!sl.in_use) continue;
            if (sl.processed_pos >= sl.prompt_len) {
                if (nb < max_batch_slots) {
                    batch[nb] = sl;
                    nb += 1;
                }
            } else if (npf < pf_slots.len) {
                pf_slots[npf] = sl;
                npf += 1;
            }
        }
        if (nb == 0 and npf == 0) return false;

        const t0_ns: u64 = if (self.prof != null) prof_mod.nowMonotonicNs() else 0;
        const dec_before = self.total_decode_steps;
        const pf_tok_before = self.total_prefill_tokens_computed;
        const had_decode = (nb > 0);
        const pf_budget = self.mixed_policy.prefillBudget(nb);
        var pf_idx: usize = 0;
        if (nb > 0 and npf > 0 and pf_budget > 0) {
            // Fuse the decode batch with the first prefill slot's chunk in one backbone pass.
            try self.runDecodeAndOptionalPrefill(batch[0..nb], pf_slots[0], false);
            pf_idx = 1;
            nb = 0;
        }
        if (!had_decode) {
            while (pf_idx < npf) : (pf_idx += 1) {
                const sl = pf_slots[pf_idx];
                const chunk_len = computePrefillChunkLen(sl, self.cfg.max_chunk);
                const is_last = sl.processed_pos + chunk_len == sl.prompt_len;
                const tok = try self.prefillChunk(sl, sl.history.items[sl.processed_pos..][0..chunk_len], @intCast(sl.processed_pos), is_last and sl.sampling.max_tokens > 0);
                try self.finishPrefillChunk(sl, chunk_len, is_last, tok, self.h.va + @as(u64, chunk_len - 1) * C.hidden * 2);
            }
        }
        if (nb > 0) try self.runDecodeAndOptionalPrefill(batch[0..nb], null, false);
        prof_mod.usdtProbe2("hix2", "lfm3_step", nb + npf, self.total_prefill_tokens_computed -| pf_tok_before);
        if (self.prof) |p| {
            const sig_ts = self.device.readSignalTs(self.rn.sig);
            const gpu_ticks = sig_ts.end_ts -| sig_ts.start_ts;
            const dec_n: usize = @intCast(self.total_decode_steps -| dec_before);
            const pf_toks: usize = @intCast(self.total_prefill_tokens_computed -| pf_tok_before);
            p.recordStepEx(prof_mod.nowMonotonicNs() -| t0_ns, gpu_ticks, dec_n, npf, pf_toks, false, self.rn.batched, false, 0);
            for (self.slots) |sl| {
                if (sl.in_use) p.onReqContext(sl.req_id, sl.prompt_len + sl.generated_count, sl.snap_pos.items.len);
            }
            self.syncProfMem();
        }
        return true;
    }

    fn record(self: *Lfm3Engine, sl: *Slot, tok: u32) !void {
        return self.emit(sl, tok, tok, if (self.eos.contains(sl.eos_token_id, tok)) "stop" else null, true, null);
    }

    /// Publish one generated slot. `key` is its prefix-cache key; `stop` ends the request with that reason.
    fn emit(self: *Lfm3Engine, sl: *Slot, tok: u32, key: u32, stop: ?[]const u8, emit_text: bool, audio: ?[]i16) !void {
        sl.generated_count += 1;
        const hit_len = sl.generated_count >= sl.sampling.max_tokens or sl.history.items.len + 1 >= self.cfg.max_seq_len;
        const finished = stop != null or hit_len;
        if (!finished) {
            try sl.history.append(self.allocator, tok);
            try sl.keys.append(self.allocator, key);
        }
        try self.deltas.append(self.allocator, .{
            .req_id = sl.req_id,
            .token_id = tok,
            .emit_text = emit_text,
            .audio = audio,
            .finished = finished,
            .finish_reason = if (stop) |r| r else if (hit_len) "length" else "",
            .prompt_tokens = sl.prompt_len,
            .completion_tokens = sl.generated_count,
            .cached_prompt_tokens = sl.cached_prompt_tokens,
        });
        if (finished) {
            // Finished before the last sampled token entered the rings: history.len == tokens consumed.
            if (sl.processed_pos == sl.history.items.len) try self.snapshot(sl, sl.processed_pos);
            self.tick += 1;
            sl.last_used = self.tick;
            sl.in_use = false;
            self.releaseImages(sl);
            self.total_requests_completed += 1;
        }
        prof_mod.usdtProbe2("hix2", "req_token", sl.req_id, tok);
        if (self.prof) |p| p.onToken(sl.req_id, tok, finished);
    }

    /// Speech request: decide what the slot just computed (hidden row at `row_va`, text token `tok` sampled from it)
    /// is, per the generation state machine, and publish it.
    fn advance(self: *Lfm3Engine, sl: *Slot, tok: u32, row_va: u64) !void {
        const sp = &sl.sp;
        const spc = &self.speech.?;
        const inter = sp.mode == .inter;
        const will_len = sl.generated_count + 1 >= sl.sampling.max_tokens or sl.history.items.len + 1 >= self.cfg.max_seq_len;
        if (sp.mode == .audio or (inter and sp.speaking)) {
            try self.rn.finalNormAsync(row_va, self.speech_h.va, 1);
            var perm: [depth_mod.num_codebooks]u8 = undefined;
            for (&perm, 0..) |*p, i| p.* = @intCast(i);
            sp.rng.random().shuffle(u8, &perm);
            var codes: speech_mod.Frame = undefined;
            try spc.depth.frame(self.speech_h.va, &perm, .{}, &sp.hist, sp.rng.random(), &codes);
            var is_eos = false;
            for (codes) |c| is_eos = is_eos or c == depth_mod.eos_code;
            if (is_eos) {
                codes = @splat(depth_mod.eos_code);
                sp.mode = .text;
            } else {
                sp.hist.push(&codes);
                try sp.frames.append(self.allocator, codes);
            }
            const pcm = try spc.pcmAfter(self.allocator, sp.frames.items, &sp.emitted, is_eos or will_len);
            errdefer self.allocator.free(pcm);
            try spc.feedback(&codes, sl.fb.va);
            sl.fb_pending = true;
            if (inter and !sp.text_done) self.blockStep(sp);
            const key: u32 = 0x8000_0000 | @as(u32, @truncate(std.hash.Wyhash.hash(0xF2A3E, std.mem.asBytes(&codes)) & 0x7fff_ffff));
            return self.emit(sl, speech_mod.audio_out_token_id, key, null, false, if (pcm.len > 0) pcm else null);
        }
        var stop: ?[]const u8 = null;
        var text = true;
        if (tok == text_end_id) {
            text = false;
            if (inter) {
                sp.text_done = true;
                sp.speaking = true;
            } else stop = "stop";
        } else if (tok == im_end_id) {
            text = false;
            stop = "stop";
        } else if (!inter) {
            if (tok == audio_start_id) {
                sp.mode = .audio;
                text = false;
            } else if (tok == mixed_start_id) {
                sp.mode = .inter;
                sp.slots_left = 6;
                sp.speaking = false;
                sp.text_done = false;
                text = false;
            }
        }
        if (inter and !sp.text_done) self.blockStep(sp);
        // A request ending on a text slot still owes the audio tail that was held back.
        var tail: ?[]i16 = null;
        if ((stop != null or will_len) and sp.frames.items.len > 0) {
            const t = try spc.pcmAfter(self.allocator, sp.frames.items, &sp.emitted, true);
            if (t.len > 0) tail = t else self.allocator.free(t);
        }
        return self.emit(sl, tok, tok, stop, text, tail);
    }

    /// Interleaved cadence: 6 text slots, then 12 audio frames, repeating.
    fn blockStep(self: *Lfm3Engine, sp: *SpeechState) void {
        _ = self;
        sp.slots_left -= 1;
        if (sp.slots_left == 0) {
            sp.speaking = !sp.speaking;
            sp.slots_left = if (sp.speaking) 12 else 6;
        }
    }

    pub fn takeDeltas(self: *Lfm3Engine, allocator: std.mem.Allocator) ![]backend_mod.TokenDelta {
        const slice = try allocator.dupe(backend_mod.TokenDelta, self.deltas.items);
        self.deltas.clearRetainingCapacity();
        return slice;
    }

    pub fn hasActiveWork(self: *const Lfm3Engine) bool {
        if (self.waiting.items.len > 0 or self.deltas.items.len > 0) return true;
        for (self.slots) |sl| if (sl.in_use) return true;
        return false;
    }

    pub fn snapshotMetrics(self: *const Lfm3Engine) api.EngineMetricsSnapshot {
        var active: usize = 0;
        for (self.slots) |sl| active += @intFromBool(sl.in_use);
        return .{
            .active_requests = active,
            .waiting_requests = self.waiting.items.len,
            .max_active_seqs = self.slots.len,
            .tp_world = 1,
            .total_prefill_tokens_computed = self.total_prefill_tokens_computed,
            .total_decode_steps = self.total_decode_steps,
            .total_requests_completed = self.total_requests_completed,
            .total_requests_cancelled = self.total_requests_cancelled,
            .total_radix_hits = self.total_prefix_hits,
            .total_vision_calls = self.total_vision_calls,
            .total_vcn_decodes = self.total_vcn_decodes,
            .total_metal_media_decodes = self.total_metal_media_decodes,
        };
    }

    pub fn loadCalibrationFile(self: *Lfm3Engine, path: []const u8) !void {
        const bytes = try util.common.readFileMalloc(self.allocator, path, 4 * 1024 * 1024);
        defer self.allocator.free(bytes);
        var next = try d1_cal.Calibration.loadFromBytes(self.allocator, bytes);
        errdefer next.deinit();
        if (self.calibration) |*old| old.deinit();
        self.calibration = next;
    }

    pub fn runDecisions(
        self: *Lfm3Engine,
        allocator: std.mem.Allocator,
        tok_opaque: ?*const anyopaque,
        body: []const u8,
    ) ![]u8 {
        if (!self.model_cfg.is_d1 and !self.cfg.is_d1) return error.UnsupportedOperation;
        const tok_ptr = tok_opaque orelse return error.MissingTokenizer;
        const tok: *const tok_mod.BpeTokenizer = @ptrCast(@alignCast(tok_ptr));
        const minfo = self.modelInfo();
        var req = try systemone_api.parseDecisionRequest(allocator, body, minfo);
        defer req.deinit();

        const sl = self.pickIdle(null) orelse return error.EngineBusy;
        const HostCtx = struct {
            eng: *Lfm3Engine,
            sl: *Slot,
            fn resetSlot(ctx_p: *anyopaque) anyerror!void {
                const hc: *@This() = @ptrCast(@alignCast(ctx_p));
                hc.sl.snap_pos.clearRetainingCapacity();
                try hc.sl.state.reset(hc.eng.allocator, hc.eng.device, &hc.eng.arena);
            }
            fn copyFn(ctx_p: *anyopaque, dst_va: u64, src_va: u64, nbytes: usize) anyerror!void {
                const hc: *@This() = @ptrCast(@alignCast(ctx_p));
                try hc.eng.copyBytes(dst_va, src_va, nbytes);
            }
            fn encodeMedia(
                ctx_p: *anyopaque,
                img: *mm.DecodedImage,
                all_items: []mm.DecodedImage,
                max_pixels: u32,
                dst_emb_va: u64,
                n_tok: u32,
                cache_base_va: u64,
                item_offsets: []const u32,
                encoded_flags: []bool,
                item_idx: usize,
            ) anyerror!void {
                const hc: *@This() = @ptrCast(@alignCast(ctx_p));
                const e = hc.eng;
                if (img.audio_f32 != null and img.is_seg) {
                    const owner = img.audio_owner;
                    const out_va = try e.audio.?.encodeAsync(e.allocator, all_items[owner].audio_f32.?);
                    for (all_items, 0..) |ri, idx| {
                        if (ri.audio_f32 == null or !ri.is_seg or ri.audio_owner != owner or encoded_flags[idx]) continue;
                        const d_va = cache_base_va + @as(u64, item_offsets[idx]) * audio_mod.out_dim * 2;
                        try e.copyBytes(d_va, out_va + @as(u64, ri.audio_start) * audio_mod.out_dim * 2, @as(usize, ri.audio_tokens) * audio_mod.out_dim * 2);
                        encoded_flags[idx] = true;
                    }
                    return;
                }
                if (img.audio_f32) |pcm| {
                    const out_va = try e.audio.?.encodeAsync(e.allocator, pcm);
                    try e.copyBytes(dst_emb_va, out_va, @as(usize, n_tok) * audio_mod.out_dim * 2);
                    encoded_flags[item_idx] = true;
                    return;
                }
                const out_va = try e.encodeImageItemAsync(img, max_pixels);
                e.total_vision_calls += 1;
                try e.copyBytes(dst_emb_va, out_va, @as(usize, n_tok) * vision_mod.out_dim * 2);
                encoded_flags[item_idx] = true;
            }
        };
        var hc = HostCtx{ .eng = self, .sl = sl };
        const host = d1_engine.DecisionHost{
            .ctx = &hc,
            .device = self.device,
            .arena = &self.arena,
            .rn = &self.rn,
            .sl_state = &sl.state,
            .h_va = self.h.va,
            .img_emb_va = if (self.vision != null or self.audio != null) sl.img_emb.va else 0,
            .img_emb_cap_tokens = if (self.vision != null or self.audio != null) max_image_tokens else 0,
            .d1_groups_va = self.d1_groups.va,
            .max_chunk = self.cfg.max_chunk,
            .max_seq_len = self.cfg.max_seq_len,
            .has_vision = self.vision != null,
            .has_audio = self.audio != null,
            .resetSlotFn = HostCtx.resetSlot,
            .encodeMediaFn = HostCtx.encodeMedia,
            .copyBytesFn = HostCtx.copyFn,
        };
        const cal_ptr: ?*const d1_cal.Calibration = if (self.calibration) |*c| c else null;
        var resp = try d1_engine.execute(allocator, &host, tok, &self.model_cfg, cal_ptr, &req);
        defer resp.deinit();
        self.total_prefill_tokens_computed += resp.input_tokens;
        self.total_requests_completed += 1;
        sl.snap_pos.clearRetainingCapacity();
        return systemone_api.formatDecisionResponseJson(allocator, &resp);
    }

    pub fn modelInfo(self: *const Lfm3Engine) backend_mod.ModelInfo {
        return .{
            .arch = self.model_cfg.arch,
            .quant_format = .none,
            .chat_template = .lfm3,
            .vocab_size = C.vocab_size,
            .max_seq_len = self.cfg.max_seq_len,
            .is_real_weights = true,
            .eos_token_ids = self.eos.ids,
            .eos_token_count = self.eos.count,
            .image_token_id = image_token_id,
            .supports_vision = self.vision != null,
            .has_vcn = self.jpegAvailable(),
            .has_hw_media = self.metalMediaAvailable(),
            .audio_token_count = if (self.audio != null) audio_mod.tokenCount else null,
            .audio_token_id = audio_token_id,
            .image_token_count = if (self.vision != null) prep.tokenCount else null,
            .vision_start_id = if (self.vision != null or self.audio != null) vision_start_id else 0,
            .vision_end_id = if (self.vision != null or self.audio != null) vision_end_id else 0,
            .is_d1 = self.model_cfg.is_d1 or self.cfg.is_d1,
            .d1_attention = self.model_cfg.d1_attention,
            .d1_set_size = self.model_cfg.d1_set_size,
            .d1_codes = self.model_cfg.d1_codes,
            .d1_numbers = self.model_cfg.d1_numbers,
            .d1_vision_max_pixels = self.model_cfg.d1_vision_max_pixels,
            .d1_box_edges = self.model_cfg.d1_box_edges,
            .d1_prompt = self.model_cfg.d1_prompt,
        };
    }

    pub fn clearRadixCache(self: *Lfm3Engine) void {
        for (self.slots) |*sl| {
            if (!sl.in_use) sl.snap_pos.clearRetainingCapacity();
        }
    }

    pub fn backend(self: *Lfm3Engine) backend_mod.EngineBackend {
        return backend_mod.EngineBackend.from(Lfm3Engine, self);
    }

    pub fn supportsSpotlight(self: *const Lfm3Engine) bool {
        if (self.rn.k.spotlight_lse == null or self.rn.k.spotlight_accum == null) return false;
        for (C.kinds) |kind| {
            if (kind == .full_attn) return true;
        }
        return false;
    }

    pub fn spotlightScore(
        self: *Lfm3Engine,
        allocator: std.mem.Allocator,
        req: backend_mod.SpotlightRequest,
    ) anyerror!backend_mod.SpotlightResult {
        if (self.hasActiveWork()) return error.EngineBusy;
        if (self.rn.k.spotlight_lse == null or self.rn.k.spotlight_accum == null) {
            return error.SpotlightNotSupported;
        }
        const prefix_len = req.prefix_tokens.len;
        if (prefix_len == 0 or req.queries.len == 0 or req.ctx_tok_end <= req.ctx_tok_start or
            req.ctx_tok_end > prefix_len or req.heads.len > backend_mod.MAX_SPOTLIGHT_HEADS)
        {
            return error.InvalidSpotlightRequest;
        }
        for (req.queries) |q| {
            const q_end = q.resolvedEnd();
            if (q.tokens.len == 0 or q.probe_start >= q_end or q_end > q.tokens.len or prefix_len + q.tokens.len > self.cfg.max_seq_len) {
                return error.InvalidSpotlightRequest;
            }
        }

        const use_sidecar = (self.spotlight_head != null and req.heads.len == 0);
        const ctx_len = req.ctx_tok_end - req.ctx_tok_start;
        if (use_sidecar) {
            try self.spotlight_head.?.validateContextLimitForMaxSeq(ctx_len, req.num_lines, self.cfg.max_seq_len);
        }
        const sidecar_needs_per_head = spotlightSidecarNeedsPerHead(
            use_sidecar,
            if (self.spotlight_head) |sh| sh.mlp_hidden else 0,
            req.num_lines,
            ctx_len,
            self.cfg.max_seq_len,
        );
        const capture_per_head = req.per_head or sidecar_needs_per_head;
        if (req.per_head and (ctx_len > backend_mod.MAX_SPOTLIGHT_PER_HEAD_CTX_TOKENS or req.queries.len > 1)) {
            return error.InvalidSpotlightRequest;
        }

        var full_layers: [C.layers]u8 = undefined;
        var num_full: usize = 0;
        var capture = runner.SpotlightCapture{
            .ctx_start = @intCast(req.ctx_tok_start),
            .ctx_len = @intCast(ctx_len),
            .query_start = 0,
            .query_end = 0,
            .inv_q_total = 1.0,
            .per_head = capture_per_head,
            .lse_va = 0,
            .out_scores_va = 0,
        };
        for (0..C.layers) |li| {
            if (C.kinds[li] == .full_attn) {
                capture.layer_full_idx[li] = @intCast(num_full);
                full_layers[num_full] = @intCast(li);
                num_full += 1;
            }
        }
        if (num_full == 0) return error.SpotlightNotSupported;

        var layer_weights: [C.layers][C.n_q]f32 = @splat(@splat(0.0));
        if (req.heads.len > 0) {
            var sub_by_layer: [C.layers]?usize = @splat(null);
            for (full_layers[0..num_full], 0..) |li, fi| {
                sub_by_layer[li] = fi;
            }
            const flat_weights = try allocator.alloc(f32, num_full * C.n_q);
            defer allocator.free(flat_weights);
            @memset(flat_weights, 0.0);
            try backend_mod.normalizeSpotlightHeadWeights(allocator, req.heads, &sub_by_layer, num_full, C.n_q, flat_weights);
            for (full_layers[0..num_full], 0..) |li, fi| {
                const src = flat_weights[fi * C.n_q ..][0..C.n_q];
                @memcpy(&layer_weights[li], src);
                var active = capture_per_head;
                for (src) |w| {
                    if (w != 0.0) active = true;
                }
                capture.layer_active[li] = active;
            }
        } else if (use_sidecar) {
            const sh = self.spotlight_head.?;
            for (full_layers[0..num_full], 0..) |li, fi| {
                if (fi < sh.n_global_layers) {
                    const off = fi * @as(usize, sh.n_q_heads);
                    const n_copy = @min(@as(usize, sh.n_q_heads), C.n_q);
                    @memcpy(layer_weights[li][0..n_copy], sh.head_weights[off .. off + n_copy]);
                }
                capture.layer_active[li] = true;
            }
        } else {
            const first_fi: usize = switch (req.thinking) {
                .low => num_full - @max(@as(usize, 1), num_full / 3),
                .med => num_full / 2,
                .high, .max => 0,
            };
            const active_layers = num_full - first_fi;
            const uniform_w: f32 = 1.0 / @as(f32, @floatFromInt(active_layers * C.n_q));
            for (full_layers[first_fi..num_full]) |li| {
                for (0..C.n_q) |h| {
                    layer_weights[li][h] = uniform_w;
                }
                capture.layer_active[li] = true;
            }
            if (capture_per_head) {
                for (full_layers[0..num_full]) |li| capture.layer_active[li] = true;
            }
        }

        var gpu_idle = true;
        const lse_bytes = @as(usize, self.cfg.max_chunk) * C.n_q * @sizeOf(f32);
        const lse_buf = try self.device.allocMem(0, lse_bytes, .host_pinned);
        defer if (gpu_idle) self.device.freeMem(lse_buf);
        capture.lse_va = lse_buf.va;

        const out_elems = if (capture_per_head) num_full * C.n_q * ctx_len else ctx_len;
        const out_bytes = out_elems * @sizeOf(f32);
        const out_buf = try self.device.allocMem(0, out_bytes, .host_pinned);
        defer if (gpu_idle) self.device.freeMem(out_buf);
        const out_host_bytes = out_buf.host_ptr orelse return error.OutOfMemory;
        capture.out_scores_va = out_buf.va;

        var hw_buf_opt: ?hal.GpuBuf = null;
        defer if (gpu_idle) {
            if (hw_buf_opt) |hb| self.device.freeMem(hb);
        };
        if (!capture_per_head) {
            const hw_bytes = num_full * C.n_q * @sizeOf(f32);
            const hw_buf = try self.device.allocMem(0, hw_bytes, .host_pinned);
            hw_buf_opt = hw_buf;
            const hw_bytes_ptr = hw_buf.host_ptr orelse return error.OutOfMemory;
            const hw_f32: [*]f32 = @ptrCast(@alignCast(hw_bytes_ptr));
            for (full_layers[0..num_full], 0..) |li, fi| {
                const off = fi * C.n_q;
                @memcpy(hw_f32[off .. off + C.n_q], &layer_weights[li]);
                capture.layer_head_w_va[li] = hw_buf.va + off * @sizeOf(f32);
            }
        }

        var inv_t_buf_opt: ?hal.GpuBuf = null;
        defer if (gpu_idle) {
            if (inv_t_buf_opt) |ib| self.device.freeMem(ib);
        };
        if (use_sidecar) {
            const sh = self.spotlight_head.?;
            if (sh.has_nonunit_temps) {
                const it_bytes = num_full * C.n_q * @sizeOf(f32);
                const it_buf = try self.device.allocMem(0, it_bytes, .host_pinned);
                inv_t_buf_opt = it_buf;
                const it_ptr = it_buf.host_ptr orelse return error.OutOfMemory;
                const it_f32: [*]f32 = @ptrCast(@alignCast(it_ptr));
                @memset(it_f32[0 .. num_full * C.n_q], 1.0);
                for (full_layers[0..num_full], 0..) |li, fi| {
                    if (fi < sh.n_global_layers) {
                        const off = fi * C.n_q;
                        const src_it = sh.layerInvTemps(fi);
                        const n_copy = @min(src_it.len, C.n_q);
                        @memcpy(it_f32[off .. off + n_copy], src_it[0..n_copy]);
                        capture.layer_head_inv_temp_va[li] = it_buf.va + off * @sizeOf(f32);
                    }
                }
            }
        }

        // Prefix-cache lookup across the shared context prefix [0..prefix_len).
        const hit = self.findHit(req.prefix_tokens, 0);
        const sl = self.pickIdle(hit.src) orelse hit.src orelse return error.EngineBusy;
        self.releaseImages(sl);
        sl.runs = &.{};
        if (hit.src) |src| {
            if (src != sl) {
                const k = hit.snap_idx + 1;
                try self.copyKvPrefix(sl, src, hit.pos, k, hit.snap_idx);
                sl.snap_pos.clearRetainingCapacity();
                sl.snap_pos.appendSliceAssumeCapacity(src.snap_pos.items[0..k]);
            } else {
                sl.snap_pos.shrinkRetainingCapacity(hit.snap_idx + 1);
                try self.copyBytes(sl.state.conv_all.va, sl.snap.va + hit.snap_idx * runner.SeqState.conv_bytes, runner.SeqState.conv_bytes);
            }
            self.total_prefix_hits += 1;
            self.total_prefix_hit_tokens += hit.pos;
        } else {
            try sl.state.reset(self.allocator, self.device, &self.arena);
            sl.snap_pos.clearRetainingCapacity();
        }
        sl.in_use = true;
        defer if (gpu_idle) {
            sl.in_use = false;
        };
        sl.sampling = .{};
        sl.steer_cache_salt = 0;
        sl.processed_pos = hit.pos;
        sl.keys.clearRetainingCapacity();
        try sl.keys.appendSlice(self.allocator, req.prefix_tokens);
        sl.history.clearRetainingCapacity();
        try sl.history.appendSlice(self.allocator, req.prefix_tokens);

        self.rn.spotlight = null;
        defer self.rn.spotlight = null;
        errdefer {
            self.rn.sync() catch {
                gpu_idle = false;
            };
        }

        // Phase 1: Prefill uncached context tokens ONCE for all questions.
        while (sl.processed_pos < prefix_len) {
            const chunk = @min(@as(usize, self.cfg.max_chunk), prefix_len - sl.processed_pos);
            _ = try self.prefillChunk(sl, req.prefix_tokens[sl.processed_pos .. sl.processed_pos + chunk], @intCast(sl.processed_pos), false);
            sl.processed_pos += chunk;
            self.total_prefill_tokens_computed += chunk;
        }
        if (hit.pos < prefix_len) {
            if (sl.snap_pos.items.len >= snapCap(self.cfg) and snapCap(self.cfg) > 0) {
                sl.snap_pos.shrinkRetainingCapacity(snapCap(self.cfg) - 1);
            }
            try self.snapshot(sl, prefix_len);
        }
        const ctx_snap_idx: ?usize = if (sl.snap_pos.items.len > 0 and sl.snap_pos.items[sl.snap_pos.items.len - 1] == prefix_len)
            sl.snap_pos.items.len - 1
        else
            null;

        const q_scores = try allocator.alloc(backend_mod.SpotlightQueryScores, req.queries.len);
        var q_done: usize = 0;
        errdefer {
            for (q_scores[0..q_done]) |qs| {
                allocator.free(qs.token_scores);
                if (qs.line_scores.len > 0) allocator.free(qs.line_scores);
                for (qs.head_scores) |hs| allocator.free(hs.token_scores);
                if (qs.head_scores.len > 0) allocator.free(qs.head_scores);
            }
            allocator.free(q_scores);
        }

        const out_f32: [*]const f32 = @ptrCast(@alignCast(out_host_bytes));

        // Phase 2: Evaluate each question's suffix against the shared prefix KV cache (0 decode tokens).
        self.rn.spotlight = &capture;
        for (req.queries, 0..) |q_item, qi| {
            if (qi > 0) {
                if (ctx_snap_idx) |sidx| {
                    try self.copyBytes(sl.state.conv_all.va, sl.snap.va + sidx * runner.SeqState.conv_bytes, runner.SeqState.conv_bytes);
                } else {
                    try sl.state.reset(self.allocator, self.device, &self.arena);
                    var ppos: usize = 0;
                    self.rn.spotlight = null;
                    while (ppos < prefix_len) {
                        const ch = @min(@as(usize, self.cfg.max_chunk), prefix_len - ppos);
                        _ = try self.prefillChunk(sl, req.prefix_tokens[ppos .. ppos + ch], @intCast(ppos), false);
                        ppos += ch;
                    }
                    self.rn.spotlight = &capture;
                }
                sl.processed_pos = prefix_len;
            }

            @memset(out_host_bytes[0..out_bytes], 0);
            const q_end = q_item.resolvedEnd();
            capture.query_start = @intCast(prefix_len + q_item.probe_start);
            capture.query_end = @intCast(prefix_len + q_end);
            capture.inv_q_total = 1.0 / @as(f32, @floatFromInt(q_end - q_item.probe_start));

            var q_off: usize = 0;
            while (q_off < q_item.tokens.len) {
                const chunk = @min(@as(usize, self.cfg.max_chunk), q_item.tokens.len - q_off);
                _ = try self.prefillChunk(sl, q_item.tokens[q_off .. q_off + chunk], @intCast(prefix_len + q_off), false);
                q_off += chunk;
                sl.processed_pos += chunk;
                self.total_prefill_tokens_computed += chunk;
            }

            if (capture_per_head and !req.per_head and use_sidecar) {
                const sh = &self.spotlight_head.?;
                const scored = try sh.scoreTokensAndLines(
                    allocator,
                    out_f32[0 .. num_full * C.n_q * ctx_len],
                    ctx_len,
                    req.num_lines,
                    req.line_entries,
                    req.line_weights,
                );
                q_scores[qi] = .{ .token_scores = scored.token_scores, .line_scores = scored.line_scores };
            } else if (req.per_head) {
                const token_scores = try allocator.alloc(f32, ctx_len);
                errdefer allocator.free(token_scores);
                @memset(token_scores, 0.0);
                const n_emit = num_full * C.n_q;
                const head_scores = try allocator.alloc(backend_mod.SpotlightHeadScores, n_emit);
                var h_done: usize = 0;
                errdefer {
                    for (head_scores[0..h_done]) |hs| allocator.free(hs.token_scores);
                    allocator.free(head_scores);
                }
                for (full_layers[0..num_full], 0..) |li, fi| {
                    for (0..C.n_q) |h| {
                        const src_off = (fi * C.n_q + h) * ctx_len;
                        const h_buf = try allocator.alloc(f32, ctx_len);
                        @memcpy(h_buf, out_f32[src_off .. src_off + ctx_len]);
                        const w = layer_weights[li][h];
                        if (w != 0.0) {
                            for (0..ctx_len) |ti| {
                                token_scores[ti] += h_buf[ti] * w;
                            }
                        }
                        head_scores[h_done] = .{
                            .layer = li,
                            .head = @intCast(h),
                            .token_scores = h_buf,
                        };
                        h_done += 1;
                    }
                }
                var line_scores: []f32 = &.{};
                if (use_sidecar and req.num_lines > 0) {
                    const sh = &self.spotlight_head.?;
                    const scored = try sh.scoreTokensAndLines(
                        allocator,
                        out_f32[0 .. num_full * C.n_q * ctx_len],
                        ctx_len,
                        req.num_lines,
                        req.line_entries,
                        req.line_weights,
                    );
                    allocator.free(scored.token_scores);
                    line_scores = scored.line_scores;
                }
                q_scores[qi] = .{ .token_scores = token_scores, .line_scores = line_scores, .head_scores = head_scores };
            } else {
                const token_scores = try allocator.alloc(f32, ctx_len);
                errdefer allocator.free(token_scores);
                @memcpy(token_scores, out_f32[0..ctx_len]);
                var line_scores: []f32 = &.{};
                if (use_sidecar and req.num_lines > 0) {
                    const sh = &self.spotlight_head.?;
                    line_scores = try sh.calibrateWeightedLines(
                        allocator,
                        token_scores,
                        req.num_lines,
                        req.line_entries,
                        req.line_weights,
                    );
                }
                q_scores[qi] = .{ .token_scores = token_scores, .line_scores = line_scores };
            }
            q_done += 1;
        }

        self.tick += 1;
        sl.last_used = self.tick;
        return .{ .query_scores = q_scores };
    }

    pub fn syncProfMem(self: *Lfm3Engine) void {
        const p = self.prof orelse return;
        const kv_tot: u64 = self.slots.len * runner.SeqState.bytesForMode(self.cfg.max_seq_len, self.cfg.kv_mode);
        const scratch_tot: u64 = runner.Runner.bytes(self.cfg.max_chunk, @intCast(self.cfg.max_active_seqs));
        var kv_used_bytes: u64 = 0;
        for (self.slots) |sl| {
            if (sl.in_use) kv_used_bytes += runner.SeqState.bytesForMode(self.cfg.max_seq_len, self.cfg.kv_mode);
        }
        p.updateMem(.{
            .vram_weights_bytes = self.arena.offset -| kv_tot -| scratch_tot,
            .vram_kv_bytes = kv_tot,
            .vram_kv_active_bytes = kv_used_bytes,
            .vram_kv_free_bytes = kv_tot -| kv_used_bytes,
            .vram_scratch_bytes = scratch_tot,
            .vram_aql_graph_bytes = self.rn.graph_cache.totalVramBytes(),
        });
    }

    pub fn formatProfileJson(self: *const Lfm3Engine, allocator: std.mem.Allocator) !?[]u8 {
        const p = self.prof orelse return null;
        return try p.formatJsonAlloc(allocator);
    }

    pub fn spotlightSidecarNeedsPerHead(
        use_sidecar: bool,
        mlp_hidden: usize,
        num_lines: usize,
        ctx_len: usize,
        max_seq_len: usize,
    ) bool {
        return use_sidecar and mlp_hidden > 0 and num_lines > 0 and ctx_len <= max_seq_len;
    }

    pub fn profSessionOpaque(self: *const Lfm3Engine) ?*anyopaque {
        return if (self.prof) |p| @ptrCast(p) else null;
    }
};

test "Lfm3 MixedBatchPolicy caps total decode+prefill tokens to dense tile_bm=64" {
    var mp = chunk_policy.MixedBatchPolicy.init(.{
        .cu_count = 72,
        .tp_world = 1,
        .tile_bm = 64,
        .fast_path_max_m = 576,
        .max_chunk = 576,
    });
    const cap_c2 = mp.mixedTotalCap(2);
    try std.testing.expectEqual(@as(usize, 64), cap_c2);
    try std.testing.expectEqual(@as(usize, 62), cap_c2 -| 2);
    try std.testing.expectEqual(@as(usize, 0), mp.prefillBudget(64));
}

test "Lfm3 estimateVramBytes includes GLP steering VRAM budget outside arena" {
    const base_cfg = EngineConfig{};
    const steered_default_cfg = EngineConfig{ .steer_file = "dummy.glp" };
    const steered_exact_cfg = EngineConfig{ .steer_file = "dummy.glp", .steer_vram_bytes = 4 * 1024 * 1024 };
    try std.testing.expectEqual(estimateArenaVramBytes(base_cfg), estimateVramBytes(base_cfg));
    try std.testing.expect(estimateVramBytes(steered_default_cfg) > estimateArenaVramBytes(steered_default_cfg));
    try std.testing.expectEqual(
        estimateArenaVramBytes(steered_exact_cfg) + 4 * 1024 * 1024,
        estimateVramBytes(steered_exact_cfg),
    );
    try std.testing.expect(Lfm3Engine.swaKvIntactForSnapshot(4096, 512));
    try std.testing.expect(Lfm3Engine.swaKvIntactForSnapshot(4352, 512));
    try std.testing.expect(!Lfm3Engine.swaKvIntactForSnapshot(4353, 512));
    try std.testing.expect(!Lfm3Engine.swaKvIntactForSnapshot(8192, 512));
}

test "Lfm3Engine spotlightScore vtable symbol compiles" {
    _ = &Lfm3Engine.spotlightScore;
    _ = &Lfm3Engine.backend;
}

test "Lfm3Engine linear-only spotlight sidecar stays on weighted capture path" {
    try std.testing.expect(!Lfm3Engine.spotlightSidecarNeedsPerHead(true, 0, 128, 131_072, 262_144));
    try std.testing.expect(Lfm3Engine.spotlightSidecarNeedsPerHead(true, 64, 128, 131_072, 262_144));
    try std.testing.expect(!Lfm3Engine.spotlightSidecarNeedsPerHead(true, 64, 0, 131_072, 262_144));
    try std.testing.expect(!Lfm3Engine.spotlightSidecarNeedsPerHead(false, 64, 128, 131_072, 262_144));
    try std.testing.expect(!Lfm3Engine.spotlightSidecarNeedsPerHead(true, 64, 128, 300_000, 262_144));
}

test "LFM3 FITQ 2.0 loader detects prefixes, sizes records, deduplicates sign_in, and uploads matrices" {
    const fitq2 = @import("../../loader/fitq2.zig");
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const MockHal = struct {
        allocs: std.ArrayList([]align(4096) u8) = .empty,
        allocator: std.mem.Allocator,

        fn gpuInfo(_: *anyopaque, _: u32) hal.GpuInfo {
            return std.mem.zeroes(hal.GpuInfo);
        }
        fn initDevices(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            unreachable;
        }
        fn deinitFn(_: *anyopaque) void {}
        fn allocMem(ctx_p: *anyopaque, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
            const self: *@This() = @ptrCast(@alignCast(ctx_p));
            const buf = self.allocator.alignedAlloc(u8, .fromByteUnits(4096), @max(bytes, 4096)) catch return error.OutOfMemory;
            @memset(buf, 0);
            self.allocs.append(self.allocator, buf) catch return error.OutOfMemory;
            return .{ .va = @intFromPtr(buf.ptr), .size = buf.len, .dev_idx = dev, .kind = kind, .handle = 1, .host_ptr = buf.ptr };
        }
        fn importDmabuf(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            unreachable;
        }
        fn freeMem(_: *anyopaque, _: hal.GpuBuf) void {}
        fn enablePeerAccess(_: *anyopaque, _: u32, _: u32, _: hal.GpuBuf) hal.Error!u64 {
            unreachable;
        }
        fn canAccessPeer(_: *anyopaque, _: u32, _: u32) bool {
            return false;
        }
        fn loadHsaco(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
            unreachable;
        }
        fn getKernel(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
            unreachable;
        }
        fn createQueue(_: *anyopaque, _: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
            unreachable;
        }
        fn destroyQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitKernel(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {
            unreachable;
        }
        fn submitKernelEx(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {
            unreachable;
        }
        fn flushQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitBarrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {
            unreachable;
        }
        fn waitSignal(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {
            unreachable;
        }
        fn pollSignal(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
        fn submitCopyAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {
            unreachable;
        }
        fn submitCopyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {
            unreachable;
        }
        fn copyH2D(_: *anyopaque, dst: hal.GpuBuf, dst_off: usize, src: []const u8) hal.Error!void {
            @memcpy(dst.host_ptr.?[dst_off..][0..src.len], src);
        }
        fn copyD2H(_: *anyopaque, dst: []u8, src: hal.GpuBuf, src_off: usize) hal.Error!void {
            @memcpy(dst, src.host_ptr.?[src_off..][0..dst.len]);
        }
        fn allocSignal(_: *anyopaque, _: u32) hal.Error!hal.Signal {
            unreachable;
        }
        fn freeSignal(_: *anyopaque, _: u32, _: hal.Signal) void {}
        fn simdCount(_: *anyopaque, _: u32) u32 {
            return 0;
        }
        fn gfxTarget(_: *anyopaque, _: u32) u32 {
            return 0;
        }
        fn beginGraphCapture(_: *anyopaque, _: hal.QueueHandle, _: *hal.AqlGraph) hal.Error!void {
            unreachable;
        }
        fn endGraphCapture(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {
            unreachable;
        }
        fn replayGraph(_: *anyopaque, _: hal.QueueHandle, _: *const hal.AqlGraph, _: ?*hal.Signal) hal.Error!void {
            unreachable;
        }
        fn deinitAll(self: *@This()) void {
            for (self.allocs.items) |b| self.allocator.free(b);
            self.allocs.deinit(self.allocator);
        }
        const vtable: hal.DeviceHAL.VTable = .{
            .gpuInfo = gpuInfo,
            .initDevices = initDevices,
            .deinit = deinitFn,
            .allocMem = allocMem,
            .importDmabuf = importDmabuf,
            .freeMem = freeMem,
            .enablePeerAccess = enablePeerAccess,
            .canAccessPeer = canAccessPeer,
            .loadHsaco = loadHsaco,
            .getKernel = getKernel,
            .createQueue = createQueue,
            .destroyQueue = destroyQueue,
            .submitKernel = submitKernel,
            .submitKernelEx = submitKernelEx,
            .flushQueue = flushQueue,
            .submitBarrier = submitBarrier,
            .waitSignal = waitSignal,
            .pollSignal = pollSignal,
            .submitCopyAsync = submitCopyAsync,
            .submitCopyBatchAsync = submitCopyBatchAsync,
            .copyH2D = copyH2D,
            .copyD2H = copyD2H,
            .allocSignal = allocSignal,
            .freeSignal = freeSignal,
            .simdCount = simdCount,
            .gfxTarget = gfxTarget,
            .beginGraphCapture = beginGraphCapture,
            .endGraphCapture = endGraphCapture,
            .replayGraph = replayGraph,
        };
    };

    const PartBuild = struct {
        st_name: []const u8,
        dtype_str: []const u8,
        shape: [3]usize,
        rank: u8,
        data: []const u8,
    };
    const RecBuild = struct {
        name: []const u8,
        rec_json: []const u8,
        sha_hex: [64]u8,
    };
    const Builder = struct {
        al: std.mem.Allocator,
        parts: std.ArrayList(PartBuild) = .empty,
        recs: std.ArrayList(RecBuild) = .empty,
        owned: std.ArrayList([]u8) = .empty,

        fn deinit(self: *@This()) void {
            for (self.owned.items) |s| self.al.free(s);
            self.owned.deinit(self.al);
            for (self.recs.items) |r| self.al.free(r.rec_json);
            self.recs.deinit(self.al);
            self.parts.deinit(self.al);
        }
        fn keep(self: *@This(), s: []u8) ![]u8 {
            try self.owned.append(self.al, s);
            return s;
        }
        fn addRec(self: *@This(), name: []const u8, rec_json: []u8, sha: [32]u8) !void {
            try self.recs.append(self.al, .{ .name = name, .rec_json = rec_json, .sha_hex = std.fmt.bytesToHex(sha, .lower) });
        }
        fn addSigns(self: *@This(), name: []const u8, k: usize) !void {
            const nw = (k + 31) / 32;
            const buf = try self.keep(try self.al.alloc(u8, nw * 4));
            for (0..nw) |i| std.mem.writeInt(u32, buf[i * 4 ..][0..4], 0x5A5A3C3C, .little);
            const pk = try self.keep(try std.fmt.allocPrint(self.al, "{s}::bits", .{name}));
            try self.parts.append(self.al, .{ .st_name = pk, .dtype_str = "U32", .shape = .{ nw, 0, 0 }, .rank = 1, .data = buf });
            var h = std.crypto.hash.sha2.Sha256.init(.{});
            h.update(buf);
            const rj = try std.fmt.allocPrint(self.al, "{{\"block\":{d},\"kind\":\"signs\",\"layer\":-1,\"n\":{d},\"parts\":{{\"bits\":\"{s}\"}},\"role\":\"signs\",\"shape\":[{d}],\"shard\":0}}", .{ k, k, pk, k });
            try self.addRec(name, rj, h.finalResult());
        }
        fn addExactBf16(self: *@This(), name: []const u8, role: []const u8, rank: u8, s0: usize, s1: usize, s2: usize, val: f32) !void {
            const elems = s0 * (if (rank >= 2) s1 else 1) * (if (rank >= 3) s2 else 1);
            const buf = try self.keep(try self.al.alloc(u8, elems * 2));
            const bits: u32 = @bitCast(val);
            const bf: u16 = @intCast(bits >> 16);
            for (0..elems) |i| std.mem.writeInt(u16, buf[i * 2 ..][0..2], bf, .little);
            const pk = try self.keep(try std.fmt.allocPrint(self.al, "{s}::data", .{name}));
            try self.parts.append(self.al, .{ .st_name = pk, .dtype_str = "BF16", .shape = .{ s0, s1, s2 }, .rank = rank, .data = buf });
            var h = std.crypto.hash.sha2.Sha256.init(.{});
            h.update(buf);
            var rj: std.Io.Writer.Allocating = .init(self.al);
            try rj.writer.print("{{\"dtype\":\"BF16\",\"kind\":\"exact\",\"layer\":0,\"parts\":{{\"data\":\"{s}\"}},\"role\":\"{s}\",\"shape\":", .{ pk, role });
            if (rank == 1)
                try rj.writer.print("[{d}]", .{s0})
            else if (rank == 2)
                try rj.writer.print("[{d},{d}]", .{ s0, s1 })
            else
                try rj.writer.print("[{d},{d},{d}]", .{ s0, s1, s2 });
            try rj.writer.print(",\"shard\":0}}", .{});
            try self.addRec(name, try rj.toOwnedSlice(), h.finalResult());
        }
        fn addInt8Row(self: *@This(), name: []const u8, role: []const u8, rows: usize, cols: usize) !void {
            const sc = try self.keep(try self.al.alloc(u8, rows * 4));
            for (0..rows) |r| std.mem.writeInt(u32, sc[r * 4 ..][0..4], @bitCast(@as(f32, 0.25)), .little);
            const q = try self.keep(try self.al.alloc(u8, rows * cols));
            @memset(q, 132); // q = 132 - 128 = 4 => 4 * 0.25 = 1.0
            const sc_k = try self.keep(try std.fmt.allocPrint(self.al, "{s}::scale", .{name}));
            const u8_k = try self.keep(try std.fmt.allocPrint(self.al, "{s}::u8", .{name}));
            try self.parts.append(self.al, .{ .st_name = sc_k, .dtype_str = "F32", .shape = .{ rows, 0, 0 }, .rank = 1, .data = sc });
            try self.parts.append(self.al, .{ .st_name = u8_k, .dtype_str = "U8", .shape = .{ rows, cols, 0 }, .rank = 2, .data = q });
            var h = std.crypto.hash.sha2.Sha256.init(.{});
            h.update(sc);
            h.update(q);
            const rj = try std.fmt.allocPrint(self.al, "{{\"kind\":\"int8row\",\"layer\":-1,\"parts\":{{\"scale\":\"{s}\",\"u8\":\"{s}\"}},\"role\":\"{s}\",\"shape\":[{d},{d}],\"shard\":0}}", .{ sc_k, u8_k, role, rows, cols });
            try self.addRec(name, rj, h.finalResult());
        }
        fn addPacked(self: *@This(), name: []const u8, code: fitq2.Code, rows: usize, cols: usize, rot_in: usize, rot_out: usize, sign_in: ?[]const u8) !void {
            const W = code.spec().W;
            var h = std.crypto.hash.sha2.Sha256.init(.{});
            var rj: std.Io.Writer.Allocating = .init(self.al);
            const sr_k = try self.keep(try std.fmt.allocPrint(self.al, "{s}::s_row", .{name}));
            const st_k = try self.keep(try std.fmt.allocPrint(self.al, "{s}::streams", .{name}));
            var os_k: []const u8 = "";
            if (rot_out > 1) {
                const nw = (rows + 31) / 32;
                const os = try self.keep(try self.al.alloc(u8, nw * 4));
                for (0..nw) |i| {
                    var word: u32 = 0xAAAAAAAA;
                    if (i + 1 == nw and (rows & 31) != 0) {
                        word &= (@as(u32, 1) << @intCast(rows & 31)) - 1;
                    }
                    std.mem.writeInt(u32, os[i * 4 ..][0..4], word, .little);
                }
                os_k = try self.keep(try std.fmt.allocPrint(self.al, "{s}::out_signs", .{name}));
                try self.parts.append(self.al, .{ .st_name = os_k, .dtype_str = "U32", .shape = .{ nw, 0, 0 }, .rank = 1, .data = os });
                h.update(os);
            }
            const sr = try self.keep(try self.al.alloc(u8, rows * 4));
            for (0..rows) |r| std.mem.writeInt(u32, sr[r * 4 ..][0..4], @bitCast(@as(f32, 0.05)), .little);
            const st_bytes = try self.keep(try self.al.alloc(u8, (cols / 16) * (rows / 16) * W * 4));
            @memset(st_bytes, 0x33);
            try self.parts.append(self.al, .{ .st_name = sr_k, .dtype_str = "F32", .shape = .{ rows, 0, 0 }, .rank = 1, .data = sr });
            try self.parts.append(self.al, .{ .st_name = st_k, .dtype_str = "U32", .shape = .{ cols / 16, rows / 16, W }, .rank = 3, .data = st_bytes });
            h.update(sr);
            h.update(st_bytes);
            if (rot_out > 1) {
                try rj.writer.print("{{\"code\":\"{s}\",\"kind\":\"packed\",\"layer\":2,\"parts\":{{\"out_signs\":\"{s}\",\"s_row\":\"{s}\",\"streams\":\"{s}\"}},\"role\":\"layers\",\"rot_in\":{d},\"rot_out\":{d},\"shape\":[{d},{d}],\"shard\":0", .{ code.name(), os_k, sr_k, st_k, rot_in, rot_out, rows, cols });
            } else {
                try rj.writer.print("{{\"code\":\"{s}\",\"kind\":\"packed\",\"layer\":2,\"parts\":{{\"s_row\":\"{s}\",\"streams\":\"{s}\"}},\"role\":\"layers\",\"rot_in\":{d},\"rot_out\":{d},\"shape\":[{d},{d}],\"shard\":0", .{ code.name(), sr_k, st_k, rot_in, rot_out, rows, cols });
            }
            if (sign_in) |sn| try rj.writer.print(",\"sign_in\":\"{s}\"", .{sn});
            try rj.writer.print(",\"unit\":{d}}}", .{@as(f32, 0.0625)});
            try self.addRec(name, try rj.toOwnedSlice(), h.finalResult());
        }
        fn addPlain8(self: *@This(), name: []const u8, rows: usize, cols: usize, rot_in: usize, rot_out: usize, sign_in: ?[]const u8) !void {
            const sr = try self.keep(try self.al.alloc(u8, rows * 4));
            for (0..rows) |r| std.mem.writeInt(u32, sr[r * 4 ..][0..4], @bitCast(@as(f32, 0.02)), .little);
            const u8_b = try self.keep(try self.al.alloc(u8, rows * cols));
            @memset(u8_b, 129);
            const sr_k = try self.keep(try std.fmt.allocPrint(self.al, "{s}::s_row", .{name}));
            const u8_k = try self.keep(try std.fmt.allocPrint(self.al, "{s}::u8", .{name}));
            try self.parts.append(self.al, .{ .st_name = sr_k, .dtype_str = "F32", .shape = .{ rows, 0, 0 }, .rank = 1, .data = sr });
            try self.parts.append(self.al, .{ .st_name = u8_k, .dtype_str = "U8", .shape = .{ rows, cols, 0 }, .rank = 2, .data = u8_b });
            var h = std.crypto.hash.sha2.Sha256.init(.{});
            h.update(sr);
            h.update(u8_b);
            var rj: std.Io.Writer.Allocating = .init(self.al);
            try rj.writer.print("{{\"kind\":\"plain8\",\"layer\":2,\"parts\":{{\"s_row\":\"{s}\",\"u8\":\"{s}\"}},\"role\":\"layers\",\"rot_in\":{d},\"rot_out\":{d},\"shape\":[{d},{d}],\"shard\":0", .{ sr_k, u8_k, rot_in, rot_out, rows, cols });
            if (sign_in) |sn| try rj.writer.print(",\"sign_in\":\"{s}\"", .{sn});
            try rj.writer.writeByte('}');
            try self.addRec(name, try rj.toOwnedSlice(), h.finalResult());
        }
        fn finish(self: *@This(), io_arg: std.Io, out_dir: []const u8, cfg_bytes: []const u8) !void {
            std.sort.pdq(RecBuild, self.recs.items, {}, struct {
                fn lt(_: void, lhs: RecBuild, rhs: RecBuild) bool {
                    return std.mem.lessThan(u8, lhs.name, rhs.name);
                }
            }.lt);
            var st_hdr: std.Io.Writer.Allocating = .init(self.al);
            defer st_hdr.deinit();
            try st_hdr.writer.writeByte('{');
            var off: u64 = 0;
            for (self.parts.items, 0..) |p, pi| {
                if (pi > 0) try st_hdr.writer.writeByte(',');
                try st_hdr.writer.print("\"{s}\":{{\"dtype\":\"{s}\",\"shape\":", .{ p.st_name, p.dtype_str });
                if (p.rank == 1)
                    try st_hdr.writer.print("[{d}]", .{p.shape[0]})
                else if (p.rank == 2)
                    try st_hdr.writer.print("[{d},{d}]", .{ p.shape[0], p.shape[1] })
                else
                    try st_hdr.writer.print("[{d},{d},{d}]", .{ p.shape[0], p.shape[1], p.shape[2] });
                try st_hdr.writer.print(",\"data_offsets\":[{d},{d}]}}", .{ off, off + p.data.len });
                off += p.data.len;
            }
            try st_hdr.writer.writeByte('}');
            while ((st_hdr.written().len % 8) != 0) try st_hdr.writer.writeByte(' ');

            const shard_name = "model-00001-of-00001.safetensors";
            const shard_path = try std.fs.path.join(self.al, &.{ out_dir, shard_name });
            defer self.al.free(shard_path);
            const sf = try std.Io.Dir.cwd().createFile(io_arg, shard_path, .{});
            defer sf.close(io_arg);
            var sh_hash = std.crypto.hash.sha2.Sha256.init(.{});
            var len_le: [8]u8 = undefined;
            std.mem.writeInt(u64, &len_le, st_hdr.written().len, .little);
            try sf.writeStreamingAll(io_arg, &len_le);
            sh_hash.update(&len_le);
            try sf.writeStreamingAll(io_arg, st_hdr.written());
            sh_hash.update(st_hdr.written());
            for (self.parts.items) |p| {
                try sf.writeStreamingAll(io_arg, p.data);
                sh_hash.update(p.data);
            }
            const shard_bytes = 8 + st_hdr.written().len + off;
            const shard_doff = 8 + st_hdr.written().len;
            const shard_sha = std.fmt.bytesToHex(sh_hash.finalResult(), .lower);

            var ts_buf: std.Io.Writer.Allocating = .init(self.al);
            defer ts_buf.deinit();
            var t_buf: std.Io.Writer.Allocating = .init(self.al);
            defer t_buf.deinit();
            try ts_buf.writer.writeByte('{');
            try t_buf.writer.writeByte('{');
            for (self.recs.items, 0..) |rb, ri| {
                if (ri > 0) {
                    try ts_buf.writer.writeByte(',');
                    try t_buf.writer.writeByte(',');
                }
                try ts_buf.writer.print("\"{s}\":\"{s}\"", .{ rb.name, &rb.sha_hex });
                try t_buf.writer.print("\"{s}\":{s}", .{ rb.name, rb.rec_json });
            }
            try ts_buf.writer.writeByte('}');
            try t_buf.writer.writeByte('}');

            const w_placeholder = "0000000000000000000000000000000000000000000000000000000000000000";
            const names_json = "{\"embedding\":\"model.language_model.embed_tokens.weight\",\"experts\":\"experts\",\"head\":\"model.language_model.embed_tokens.weight\",\"layers\":\"model.language_model.layers.\"}";
            var man_aw: std.Io.Writer.Allocating = .init(self.al);
            defer man_aw.deinit();
            try man_aw.writer.print(
                "{{\"format\":\"FITQ\",\"meta\":{{\"names\":{s},\"shards\":[{{\"bytes\":{d},\"data_offset\":{d},\"file\":\"{s}\",\"group\":\"model\",\"sha256\":\"{s}\"}}],\"signature\":\"{s}\",\"snapshot\":\"2.0\",\"tensor_sha256\":{s},\"weights_sha256\":\"{s}\"}},\"tensors\":{s},\"tile_order\":\"input_major\",\"version\":2}}",
                .{ names_json, shard_bytes, shard_doff, shard_name, &shard_sha, w_placeholder, ts_buf.written(), w_placeholder, t_buf.written() },
            );
            const man_bytes = man_aw.written();

            const parsed = try std.json.parseFromSlice(std.json.Value, self.al, t_buf.written(), .{});
            defer parsed.deinit();
            var wh = std.crypto.hash.sha2.Sha256.init(.{});
            wh.update("{\"tensor_sha256\":");
            wh.update(ts_buf.written());
            wh.update(",\"tensors\":{");
            for (self.recs.items, 0..) |rb, ri| {
                if (ri > 0) wh.update(",");
                const kh = try std.fmt.allocPrint(self.al, "\"{s}\":{{", .{rb.name});
                defer self.al.free(kh);
                wh.update(kh);
                const obj = parsed.value.object.get(rb.name).?.object;
                var okeys: std.ArrayList([]const u8) = .empty;
                defer okeys.deinit(self.al);
                var it = obj.iterator();
                while (it.next()) |e| {
                    if (std.mem.eql(u8, e.key_ptr.*, "parts") or std.mem.eql(u8, e.key_ptr.*, "shard")) continue;
                    try okeys.append(self.al, e.key_ptr.*);
                }
                std.sort.pdq([]const u8, okeys.items, {}, struct {
                    fn lt(_: void, lhs: []const u8, rhs: []const u8) bool {
                        return std.mem.lessThan(u8, lhs, rhs);
                    }
                }.lt);
                for (okeys.items, 0..) |k, ki| {
                    if (ki > 0) wh.update(",");
                    const v = obj.get(k).?;
                    if (std.mem.eql(u8, k, "unit")) {
                        const fv: f64 = switch (v) {
                            .float => v.float,
                            .integer => @floatFromInt(v.integer),
                            else => unreachable,
                        };
                        var ub: [17]u8 = undefined;
                        wh.update(std.fmt.bufPrint(&ub, "\"unit\":\"{x:0>8}\"", .{@as(u32, @bitCast(@as(f32, @floatCast(fv))))}) catch unreachable);
                    } else {
                        const vj = try std.json.Stringify.valueAlloc(self.al, v, .{ .whitespace = .minified });
                        defer self.al.free(vj);
                        const kvs = try std.fmt.allocPrint(self.al, "\"{s}\":{s}", .{ k, vj });
                        defer self.al.free(kvs);
                        wh.update(kvs);
                    }
                }
                wh.update("}");
            }
            wh.update("}}");
            const w_hex_real = std.fmt.bytesToHex(wh.finalResult(), .lower);
            const w_idx = std.mem.indexOf(u8, man_bytes, "\"weights_sha256\":\"").? + "\"weights_sha256\":\"".len;
            @memcpy(man_bytes[w_idx..][0..64], &w_hex_real);

            var sh = std.crypto.hash.sha2.Sha256.init(.{});
            sh.update(man_bytes);
            const sig_hex = std.fmt.bytesToHex(sh.finalResult(), .lower);
            const sig_idx = std.mem.indexOf(u8, man_bytes, "\"signature\":\"").? + "\"signature\":\"".len;
            @memcpy(man_bytes[sig_idx..][0..64], &sig_hex);

            const cfg_p = try std.fs.path.join(self.al, &.{ out_dir, "config.json" });
            defer self.al.free(cfg_p);
            try std.Io.Dir.cwd().writeFile(io_arg, .{ .sub_path = cfg_p, .data = cfg_bytes });
            const man_p = try std.fs.path.join(self.al, &.{ out_dir, fitq2.manifest_filename });
            defer self.al.free(man_p);
            try std.Io.Dir.cwd().writeFile(io_arg, .{ .sub_path = man_p, .data = man_bytes });
        }
    };

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(dir_path);

    const cfg_json =
        \\{
        \\  "architectures": ["Lfm3OmniForConditionalGeneration"],
        \\  "model_type": "lfm3_omni",
        \\  "quantization_config": {
        \\    "quant_method": "fitq",
        \\    "manifest": "fitq_manifest.json",
        \\    "tile_order": "input_major",
        \\    "version": "2.0"
        \\  },
        \\  "text_config": {
        \\    "hidden_size": 2048, "intermediate_size": 7680, "head_dim": 128,
        \\    "num_attention_heads": 16, "num_key_value_heads": 4, "num_hidden_layers": 24,
        \\    "vocab_size": 128000,
        \\    "layer_types": [
        \\      "conv","conv","full_attention","conv","sliding_attention","conv",
        \\      "full_attention","conv","sliding_attention","conv","full_attention","conv",
        \\      "sliding_attention","conv","full_attention","conv","sliding_attention","conv",
        \\      "full_attention","conv","sliding_attention","conv","full_attention","conv"
        \\    ]
        \\  }
        \\}
    ;

    var b: Builder = .{ .al = allocator };
    defer b.deinit();
    try b.addSigns("sig.in128", 128);
    try b.addExactBf16("model.language_model.embed_tokens.weight", "embedding", 2, 16, 128, 0, 1.5);
    try b.addExactBf16("model.language_model.layers.0.operator_norm.weight", "layers", 1, 128, 0, 0, 0.5);
    try b.addExactBf16("model.language_model.layers.0.conv.conv.weight", "layers", 3, 128, 1, 7, 0.25);
    try b.addPacked("model.language_model.layers.2.self_attn.q_proj.weight", .fq4, 128, 128, 128, 128, "sig.in128");
    try b.addPacked("model.language_model.layers.2.self_attn.k_proj.weight", .fq2p5, 64, 128, 128, 1, "sig.in128");
    try b.addPacked("model.language_model.layers.2.self_attn.gate_proj.weight", .fq4, 16, 128, 128, 16, "sig.in128");
    try b.addPlain8("model.language_model.layers.2.self_attn.v_proj.weight", 64, 128, 1, 1, null);
    try b.addInt8Row("model.language_model.layers.2.self_attn.o_proj.weight", "layers", 16, 128);
    try b.finish(io, dir_path, cfg_json);

    try std.testing.expect(loader_mod.isFitq2Path(io, dir_path));
    var opened = try fitq_loader_common.openFitq2ContainerAndConfig(allocator, io, dir_path, null, true);
    defer opened.c.close();
    try cfgm.checkAgainst(&opened.mc);
    try std.testing.expectEqual(model_config.QuantFormat.fitq, opened.mc.quant_format);
    try std.testing.expectEqual(@as(u32, 2), opened.mc.quant_version);

    const idx = opened.c.index();
    try std.testing.expectEqual(loader_mod.TextPrefix.model_language_model, try loader_mod.detectTextPrefixInFitq2(idx, "model.language_model.embed_tokens.weight"));

    const src = fitq_loader_common.Fitq2Source{ .head = &opened.c.head, .c_opt = &opened.c, .dir_path = opened.dir_path };
    const q_rec = try idx.lookup("model.language_model.layers.2.self_attn.q_proj.weight", null);
    const norm_rec = try idx.lookup("model.language_model.layers.0.operator_norm.weight", null);
    const i8_rec = try idx.lookup("model.language_model.layers.2.self_attn.o_proj.weight", null);
    try std.testing.expectEqual(@as(u64, 128 * 2 + 256), loader_mod.estimateFitq2RecordVramBytes(norm_rec));
    try std.testing.expectEqual(@as(u64, 16 * 128 * 2 + 256), loader_mod.estimateFitq2RecordVramBytes(i8_rec));
    try std.testing.expectEqual(fitq_loader_common.headerRecordBytes(q_rec) + 512, loader_mod.estimateFitq2RecordVramBytes(q_rec));

    var mock = MockHal{ .allocator = allocator };
    defer mock.deinitAll();
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &MockHal.vtable };
    var arena = try arena_mod.VramArena.init(dev, 0, 8 * 1024 * 1024, .host_pinned);
    defer arena.deinit(dev);
    var sign_cache = fitq_loader_common.SignCache.init(allocator);
    defer sign_cache.deinit();

    // Exact BF16 norm and rank-3 conv weight decode to FP16 on device.
    const norm_sl = try loader_mod.uploadFitq2F16Tensor(allocator, dev, &arena, &src, "model.language_model.layers.0.operator_norm.weight", 128);
    var norm_got: [128]u16 = undefined;
    try arena.copyOut(dev, std.mem.sliceAsBytes(&norm_got), norm_sl);
    try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, 0.5))), norm_got[0]);
    const conv_sl = try loader_mod.uploadFitq2F16Tensor(allocator, dev, &arena, &src, "model.language_model.layers.0.conv.conv.weight", 128 * 7);
    var conv_got: [128 * 7]u16 = undefined;
    try arena.copyOut(dev, std.mem.sliceAsBytes(&conv_got), conv_sl);
    try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, 0.25))), conv_got[0]);

    // Packed FITQ 2.0 matrices deduplicate sign_in and preserve flags/rotations.
    const qm = (try loader_mod.uploadFitq2Mat(allocator, dev, &arena, &src, &sign_cache, "model.language_model.layers.2.self_attn.q_proj.weight", 128, 128)).fitq2.?;
    const km = (try loader_mod.uploadFitq2Mat(allocator, dev, &arena, &src, &sign_cache, "model.language_model.layers.2.self_attn.k_proj.weight", 64, 128)).fitq2.?;
    const gm = (try loader_mod.uploadFitq2Mat(allocator, dev, &arena, &src, &sign_cache, "model.language_model.layers.2.self_attn.gate_proj.weight", 16, 128)).fitq2.?;
    const vm = (try loader_mod.uploadFitq2Mat(allocator, dev, &arena, &src, &sign_cache, "model.language_model.layers.2.self_attn.v_proj.weight", 64, 128)).fitq2.?;
    const om = try loader_mod.uploadFitq2Mat(allocator, dev, &arena, &src, &sign_cache, "model.language_model.layers.2.self_attn.o_proj.weight", 16, 128);

    try std.testing.expect(qm.isFitq2());
    try std.testing.expectEqual(abi.HIX2_FITQ_CODE_FQ4, qm.desc.code);
    try std.testing.expect((qm.desc.flags & abi.HIX2_FITQ_FLAG_OUT_ROT) != 0);
    try std.testing.expect((qm.desc.flags & abi.HIX2_FITQ_FLAG_INPUT_MAJOR) != 0);
    try std.testing.expect(qm.desc.sign_in_va != 0);
    try std.testing.expectEqual(qm.desc.sign_in_va, km.desc.sign_in_va);
    try std.testing.expectEqual(qm.desc.sign_in_va, gm.desc.sign_in_va);
    try std.testing.expectEqual(@as(u32, 16), gm.desc.rot_out);
    try std.testing.expectEqual(abi.HIX2_FITQ_CODE_V2_PLAIN8, vm.desc.code);
    try std.testing.expectEqual(@as(u64, 0), vm.desc.sign_in_va);
    try std.testing.expect(om.f16 != 0 and om.fitq2 == null);

    // Shape and rotation-limit guards fail closed.
    try std.testing.expectError(
        error.InvalidFitqShape,
        loader_mod.uploadFitq2Mat(allocator, dev, &arena, &src, &sign_cache, "model.language_model.layers.2.self_attn.q_proj.weight", 64, 128),
    );
    const saved_rot_out = @constCast(q_rec).rot_out;
    @constCast(q_rec).rot_out = 256;
    defer @constCast(q_rec).rot_out = saved_rot_out;
    try std.testing.expectError(
        error.UnsupportedFitqRotation,
        loader_mod.uploadFitq2Mat(allocator, dev, &arena, &src, &sign_cache, "model.language_model.layers.2.self_attn.q_proj.weight", 128, 128),
    );

    // openMultimodalPack: text-only FITQ 2.0 dir returns null cleanly.
    try std.testing.expect((try openMultimodalPack(allocator, io, dir_path, true, .{ .vision = true, .audio = true, .speech = true })) == null);

    // openMultimodalPack: multimodal FITQ 2.0 dir materializes requested towers as F16 and cleans up temp file.
    var mm_tmp = std.testing.tmpDir(.{});
    defer mm_tmp.cleanup();
    const mm_dir = try mm_tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(mm_dir);
    var mb: Builder = .{ .al = allocator };
    defer mb.deinit();
    try mb.addExactBf16("model.language_model.embed_tokens.weight", "embedding", 2, 2, 4, 0, 1.0);
    try mb.addExactBf16("model.vision_tower.patchifier.weight", "vision", 2, 2, 4, 0, 0.5);
    try mb.addExactBf16("model.audio_encoder.downsample.conv_in.weight", "audio", 2, 2, 4, 0, 0.25);
    try mb.addExactBf16("model.depth_decoder.depth_linear.weight", "speech", 2, 2, 4, 0, 0.75);
    try mb.addExactBf16("audio_tokenizer.decoder.lin.weight", "speech", 2, 2, 4, 0, 1.5);
    try mb.addExactBf16("model.codebook_embedding.weight", "speech", 2, 2, 4, 0, -0.5);
    try mb.finish(io, mm_dir, cfg_json);

    var mm_p = (try openMultimodalPack(allocator, io, mm_dir, true, .{ .vision = true, .audio = true, .speech = true })).?;
    const tmp_owned = try allocator.dupe(u8, mm_p.tmp_path.?);
    defer allocator.free(tmp_owned);
    try std.testing.expect(mm_p.pack.getEntry("model.vision_tower.patchifier.weight") != null);
    try std.testing.expect(mm_p.pack.getEntry("model.audio_encoder.downsample.conv_in.weight") != null);
    try std.testing.expect(mm_p.pack.getEntry("model.depth_decoder.depth_linear.weight") != null);
    try std.testing.expect(mm_p.pack.getEntry("audio_tokenizer.decoder.lin.weight") != null);
    try std.testing.expect(mm_p.pack.getEntry("model.codebook_embedding.weight") != null);
    try std.testing.expect(mm_p.pack.getEntry("model.language_model.embed_tokens.weight") == null);
    const v_raw = try mm_p.pack.readEntryAlloc(allocator, "model.vision_tower.patchifier.weight");
    defer allocator.free(v_raw);
    try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, 0.5))), std.mem.readInt(u16, v_raw[0..2], .little));
    mm_p.deinit();
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(io, tmp_owned, .{}));

    // openMultimodalPack: respects tower enable flags.
    var vis_only = (try openMultimodalPack(allocator, io, mm_dir, true, .{ .vision = true, .audio = false, .speech = false })).?;
    defer vis_only.deinit();
    try std.testing.expect(vis_only.pack.getEntry("model.vision_tower.patchifier.weight") != null);
    try std.testing.expect(vis_only.pack.getEntry("model.audio_encoder.downsample.conv_in.weight") == null);
    try std.testing.expect(vis_only.pack.getEntry("model.depth_decoder.depth_linear.weight") == null);

    // openMultimodalPack: prefers sibling multimodal.hix2pack with zero temp file.
    const sib_path = try std.fs.path.join(allocator, &.{ mm_dir, "multimodal.hix2pack" });
    defer allocator.free(sib_path);
    const f16_dummy: [8]u16 = @splat(@bitCast(@as(f16, 2.0)));
    _ = try hix2pack.writePackFile(allocator, sib_path, .{}, &.{.{
        .name = "model.vision_tower.patchifier.weight",
        .dtype = .f16,
        .shape = &.{ 2, 4 },
        .data = std.mem.sliceAsBytes(&f16_dummy),
    }});
    var sib_p = (try openMultimodalPack(allocator, io, mm_dir, true, .{ .vision = true, .audio = false, .speech = false })).?;
    defer sib_p.deinit();
    try std.testing.expect(sib_p.tmp_path == null);
    const sib_raw = try sib_p.pack.readEntryAlloc(allocator, "model.vision_tower.patchifier.weight");
    defer allocator.free(sib_raw);
    try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, 2.0))), std.mem.readInt(u16, sib_raw[0..2], .little));
}
