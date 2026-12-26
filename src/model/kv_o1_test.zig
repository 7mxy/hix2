//! Standalone verification & GPU parity runner (`kv-o1-smoke`) for Track 6 `KirKvO1`.
//! Runs on Apple Silicon Metal 4/NAX (`kv_o1_metal.metallib`) and AMD RDNA KFD (`kv_o1_kir.hsaco`)
//! without touching `src/main.zig`.
const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const hal = @import("../hal/hal.zig");
const kv_o1 = @import("../mem/kv_o1.zig");

const use_metal = builtin.os.tag == .macos and build_options.build_metal;
const use_kfd = builtin.os.tag == .linux;

const metal_hal = if (use_metal) @import("../hal/metal_hal.zig") else struct {};
const kfd_aql = if (use_kfd) @import("../hal/kfd_aql.zig") else struct {};

fn splitmix64(x_in: u64) u64 {
    var x = x_in +% 0x9E37_79B9_7F4A_7C15;
    x = (x ^ (x >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    x = (x ^ (x >> 27)) *% 0x94D0_49BB_1331_11EB;
    return x ^ (x >> 31);
}

fn randUniform(seed: *u64, lo: f32, hi: f32) f32 {
    seed.* = splitmix64(seed.*);
    const u = @as(f32, @floatFromInt(seed.* & 0xFFFF_FF)) / 16777216.0;
    return lo + (hi - lo) * u;
}

fn f32ToF16Bits(x: f32) u16 {
    return @bitCast(@as(f16, @floatCast(x)));
}

fn f16BitsToF32(b: u16) f32 {
    const h: f16 = @bitCast(b);
    return @floatCast(h);
}

fn allocAndUpload(
    device: hal.DeviceHAL,
    dev_idx: u32,
    bytes: []const u8,
) !hal.GpuBuf {
    const sz = if (bytes.len > 0) bytes.len else 64;
    const buf = try device.allocMem(dev_idx, sz, .device_cached);
    errdefer device.freeMem(buf);
    if (bytes.len > 0) {
        try device.copyH2D(buf, 0, bytes);
    }
    return buf;
}

fn waitDispatch(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
) !void {
    try device.waitSignal(q, sig, hal.DEFAULT_WAIT_TIMEOUT_NS);
}

fn maxAbsDiffSlice(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var m: f32 = 0.0;
    for (a, b) |x, y| {
        const d = @abs(x - y);
        if (!std.math.isFinite(d)) return std.math.inf(f32);
        if (d > m) m = d;
    }
    return m;
}

fn runSalienceParity(
    alloc: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    kern: hal.KernelDesc,
    n_rows: u32,
    vocab: u32,
    stride: u32,
    use_ext_boost: bool,
    read_only_ema: bool,
    seed_val: u64,
) !f32 {
    var seed = seed_val;
    const logits = try alloc.alloc(f32, @as(usize, n_rows) * stride);
    defer alloc.free(logits);
    @memset(logits, 999.0); // sentinel in padded stride lanes
    for (0..n_rows) |r| {
        for (0..vocab) |c| {
            logits[r * stride + c] = randUniform(&seed, -6.0, 6.0);
        }
    }
    // Inject a tight decision fork on row 0.
    if (vocab >= 2) {
        logits[0] = 6.5;
        logits[1] = 6.42;
    }

    const targets = try alloc.alloc(u32, n_rows);
    defer alloc.free(targets);
    const ext = try alloc.alloc(f32, n_rows);
    defer alloc.free(ext);
    for (0..n_rows) |r| {
        targets[r] = @intCast((r * 37 + 1) % vocab);
        ext[r] = if (use_ext_boost) randUniform(&seed, 0.0, 2.5) else 0.0;
    }

    var h_ema_cpu: f32 = 1.25;
    var h_ema_gpu_init = [_]f32{h_ema_cpu};
    const out_sal_cpu = try alloc.alloc(f32, n_rows);
    defer alloc.free(out_sal_cpu);
    const out_surp_cpu = try alloc.alloc(f32, n_rows);
    defer alloc.free(out_surp_cpu);
    const out_marg_cpu = try alloc.alloc(f32, n_rows);
    defer alloc.free(out_marg_cpu);
    const out_top1_cpu = try alloc.alloc(u32, n_rows);
    defer alloc.free(out_top1_cpu);

    const w_surp: f32 = 1.0;
    const w_fork: f32 = 0.7;
    const w_ext: f32 = 0.9;
    const ema_alpha: f32 = 0.1;
    const eps: f32 = 1e-6;

    for (0..n_rows) |r| {
        const res = kv_o1.salienceScoreCpu(
            logits[r * stride ..][0..vocab],
            targets[r],
            &h_ema_cpu,
            ext[r],
            w_surp,
            w_fork,
            w_ext,
            ema_alpha,
            eps,
            read_only_ema or (n_rows != 1),
        );
        out_sal_cpu[r] = res.salience;
        out_surp_cpu[r] = res.surprisal;
        out_marg_cpu[r] = res.margin;
        out_top1_cpu[r] = res.top1_id;
    }

    const b_logits = try allocAndUpload(device, dev_idx, std.mem.sliceAsBytes(logits));
    defer device.freeMem(b_logits);
    const b_targets = try allocAndUpload(device, dev_idx, std.mem.sliceAsBytes(targets));
    defer device.freeMem(b_targets);
    const b_ema = try allocAndUpload(device, dev_idx, std.mem.sliceAsBytes(&h_ema_gpu_init));
    defer device.freeMem(b_ema);
    const b_ext = try allocAndUpload(device, dev_idx, std.mem.sliceAsBytes(ext));
    defer device.freeMem(b_ext);
    const b_sal = try device.allocMem(dev_idx, @max(@as(usize, n_rows) * 4, 64), .device_cached);
    defer device.freeMem(b_sal);
    const b_surp = try device.allocMem(dev_idx, @max(@as(usize, n_rows) * 4, 64), .device_cached);
    defer device.freeMem(b_surp);
    const b_marg = try device.allocMem(dev_idx, @max(@as(usize, n_rows) * 4, 64), .device_cached);
    defer device.freeMem(b_marg);
    const b_top1 = try device.allocMem(dev_idx, @max(@as(usize, n_rows) * 4, 64), .device_cached);
    defer device.freeMem(b_top1);

    var flags: u32 = 0;
    if (use_ext_boost) flags |= kv_o1.SAL_FLAG_EXT_BOOST;
    if (read_only_ema) flags |= kv_o1.SAL_FLAG_READ_ONLY_EMA;

    const args = kv_o1.SalienceArgs{
        .logits_va = b_logits.va,
        .target_ids_va = b_targets.va,
        .h_ema_va = b_ema.va,
        .ext_boost_va = if (use_ext_boost) b_ext.va else 0,
        .out_salience_va = b_sal.va,
        .out_surprisal_va = b_surp.va,
        .out_margin_va = b_marg.va,
        .out_top1_id_va = b_top1.va,
        .n_rows = n_rows,
        .vocab_size = vocab,
        .logits_stride = stride,
        .flags = flags,
        .w_surprisal = w_surp,
        .w_fork = w_fork,
        .w_ext = w_ext,
        .ema_alpha = ema_alpha,
        .eps = eps,
    };

    try device.submitKernel(q, kern, .{ n_rows, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), sig);
    try waitDispatch(device, q, sig);

    const out_sal_gpu = try alloc.alloc(f32, n_rows);
    defer alloc.free(out_sal_gpu);
    const out_surp_gpu = try alloc.alloc(f32, n_rows);
    defer alloc.free(out_surp_gpu);
    const out_marg_gpu = try alloc.alloc(f32, n_rows);
    defer alloc.free(out_marg_gpu);
    const out_top1_gpu = try alloc.alloc(u32, n_rows);
    defer alloc.free(out_top1_gpu);
    var h_ema_gpu_out = [_]f32{0.0};

    try device.copyD2H(std.mem.sliceAsBytes(out_sal_gpu), b_sal, 0);
    try device.copyD2H(std.mem.sliceAsBytes(out_surp_gpu), b_surp, 0);
    try device.copyD2H(std.mem.sliceAsBytes(out_marg_gpu), b_marg, 0);
    try device.copyD2H(std.mem.sliceAsBytes(out_top1_gpu), b_top1, 0);
    try device.copyD2H(std.mem.sliceAsBytes(&h_ema_gpu_out), b_ema, 0);

    var max_err = maxAbsDiffSlice(out_sal_cpu, out_sal_gpu);
    max_err = @max(max_err, maxAbsDiffSlice(out_surp_cpu, out_surp_gpu));
    max_err = @max(max_err, maxAbsDiffSlice(out_marg_cpu, out_marg_gpu));
    max_err = @max(max_err, @abs(h_ema_cpu - h_ema_gpu_out[0]));
    for (0..n_rows) |r| {
        if (out_top1_cpu[r] != out_top1_gpu[r]) return error.Top1Mismatch;
    }
    if (max_err > 1e-3) return error.SalienceParityExceeded;
    return max_err;
}

fn runFwParity(
    alloc: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k_delta: hal.KernelDesc,
    k_fuse: hal.KernelDesc,
    n_tokens: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    d_k: u32,
    d_v: u32,
    gamma: f32,
    eta: f32,
    trust_max: f32,
    empty_tier1_passthrough: bool,
    seed_val: u64,
) !struct { delta_err: f32, fuse_err: f32 } {
    var seed = seed_val;
    const eps: f32 = 1e-6;
    const k_len = @as(usize, n_tokens) * n_kv_heads * d_k;
    const v_len = @as(usize, n_tokens) * n_kv_heads * d_v;
    const s_len = @as(usize, n_kv_heads) * d_k * d_v;
    const z_len = @as(usize, n_kv_heads) * d_k;
    const e_len = @as(usize, n_tokens) * n_kv_heads;
    const q_len = @as(usize, n_q_heads) * d_k;
    const o_len = @as(usize, n_q_heads) * d_v;

    const k_buf = try alloc.alloc(u16, k_len);
    defer alloc.free(k_buf);
    const v_buf = try alloc.alloc(u16, v_len);
    defer alloc.free(v_buf);
    const q_buf = try alloc.alloc(u16, q_len);
    defer alloc.free(q_buf);
    const exact_buf = try alloc.alloc(u16, o_len);
    defer alloc.free(exact_buf);
    const gate_buf = try alloc.alloc(f32, n_q_heads);
    defer alloc.free(gate_buf);

    for (k_buf) |*x| x.* = f32ToF16Bits(randUniform(&seed, -2.0, 2.0));
    for (v_buf) |*x| x.* = f32ToF16Bits(randUniform(&seed, -1.5, 1.5));
    for (q_buf) |*x| x.* = f32ToF16Bits(randUniform(&seed, -2.0, 2.0));
    for (exact_buf) |*x| x.* = f32ToF16Bits(randUniform(&seed, -1.0, 1.0));
    for (gate_buf, 0..) |*g, i| {
        g.* = if (empty_tier1_passthrough)
            0.0
        else
            -6.0 + 12.0 * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(@max(n_q_heads, 1)));
    }
    if (!empty_tier1_passthrough and n_tokens == 1 and n_kv_heads == 1 and n_q_heads == 1) {
        // Exact needle query test: q == k, gate strongly favoring Tier 1.
        @memcpy(q_buf, k_buf);
        gate_buf[0] = -20.0;
    }

    const s_cpu = try alloc.alloc(f32, s_len);
    defer alloc.free(s_cpu);
    const z_cpu = try alloc.alloc(f32, z_len);
    defer alloc.free(z_cpu);
    const er_cpu = try alloc.alloc(f32, e_len);
    defer alloc.free(er_cpu);
    const fused_cpu = try alloc.alloc(u16, o_len);
    defer alloc.free(fused_cpu);
    @memset(s_cpu, 0.0);
    @memset(z_cpu, 0.0);
    @memset(er_cpu, 0.0);

    if (!empty_tier1_passthrough) {
        for (0..n_tokens) |t| {
            for (0..n_kv_heads) |h| {
                const th = t * n_kv_heads + h;
                er_cpu[th] = kv_o1.fwDeltaUpdateSingleHeadCpu(
                    k_buf[th * d_k ..][0..d_k],
                    v_buf[th * d_v ..][0..d_v],
                    s_cpu[h * d_k * d_v ..][0 .. d_k * d_v],
                    z_cpu[h * d_k ..][0..d_k],
                    gamma,
                    eta,
                    trust_max,
                    eps,
                );
            }
        }
    }

    const q_per_kv = n_q_heads / n_kv_heads;
    for (0..n_q_heads) |qh| {
        const kvh = qh / q_per_kv;
        kv_o1.fwQueryFuseSingleHeadCpu(
            q_buf[qh * d_k ..][0..d_k],
            s_cpu[kvh * d_k * d_v ..][0 .. d_k * d_v],
            z_cpu[kvh * d_k ..][0..d_k],
            exact_buf[qh * d_v ..][0..d_v],
            fused_cpu[qh * d_v ..][0..d_v],
            gate_buf[qh],
            eps,
        );
    }

    const b_k = try allocAndUpload(device, dev_idx, std.mem.sliceAsBytes(k_buf));
    defer device.freeMem(b_k);
    const b_v = try allocAndUpload(device, dev_idx, std.mem.sliceAsBytes(v_buf));
    defer device.freeMem(b_v);
    const b_q = try allocAndUpload(device, dev_idx, std.mem.sliceAsBytes(q_buf));
    defer device.freeMem(b_q);
    const b_exact = try allocAndUpload(device, dev_idx, std.mem.sliceAsBytes(exact_buf));
    defer device.freeMem(b_exact);
    const b_gate = try allocAndUpload(device, dev_idx, std.mem.sliceAsBytes(gate_buf));
    defer device.freeMem(b_gate);

    const s_zero = try alloc.alloc(f32, s_len);
    defer alloc.free(s_zero);
    const z_zero = try alloc.alloc(f32, z_len);
    defer alloc.free(z_zero);
    @memset(s_zero, 0.0);
    @memset(z_zero, 0.0);

    const b_s = try allocAndUpload(device, dev_idx, std.mem.sliceAsBytes(s_zero));
    defer device.freeMem(b_s);
    const b_z = try allocAndUpload(device, dev_idx, std.mem.sliceAsBytes(z_zero));
    defer device.freeMem(b_z);
    const b_er = try device.allocMem(dev_idx, @max(e_len * 4, 64), .device_cached);
    defer device.freeMem(b_er);
    const b_fused = try device.allocMem(dev_idx, @max(o_len * 2, 64), .device_cached);
    defer device.freeMem(b_fused);

    var delta_err: f32 = 0.0;
    if (!empty_tier1_passthrough) {
        const d_args = kv_o1.FwDeltaArgs{
            .k_va = b_k.va,
            .v_va = b_v.va,
            .state_s_va = b_s.va,
            .norm_z_va = b_z.va,
            .err_ratio_va = b_er.va,
            .n_tokens = n_tokens,
            .n_kv_heads = n_kv_heads,
            .d_k = d_k,
            .d_v = d_v,
            .gamma = gamma,
            .eta = eta,
            .trust_max_norm = trust_max,
            .eps = eps,
        };
        try device.submitKernel(q, k_delta, .{ n_kv_heads, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
        try waitDispatch(device, q, sig);

        const s_gpu = try alloc.alloc(f32, s_len);
        defer alloc.free(s_gpu);
        const z_gpu = try alloc.alloc(f32, z_len);
        defer alloc.free(z_gpu);
        const er_gpu = try alloc.alloc(f32, e_len);
        defer alloc.free(er_gpu);

        try device.copyD2H(std.mem.sliceAsBytes(s_gpu), b_s, 0);
        try device.copyD2H(std.mem.sliceAsBytes(z_gpu), b_z, 0);
        try device.copyD2H(std.mem.sliceAsBytes(er_gpu), b_er, 0);

        delta_err = @max(maxAbsDiffSlice(s_cpu, s_gpu), maxAbsDiffSlice(z_cpu, z_gpu));
        delta_err = @max(delta_err, maxAbsDiffSlice(er_cpu, er_gpu));
        if (delta_err > 1e-3) return error.FwDeltaParityExceeded;
    }

    const q_args = kv_o1.FwQueryFuseArgs{
        .q_va = b_q.va,
        .state_s_va = b_s.va,
        .norm_z_va = b_z.va,
        .exact_out_va = b_exact.va,
        .fused_out_va = b_fused.va,
        .gate_va = b_gate.va,
        .n_q_heads = n_q_heads,
        .n_kv_heads = n_kv_heads,
        .d_k = d_k,
        .d_v = d_v,
        .gate_logit = 0.0,
        .eps = eps,
    };
    try device.submitKernel(q, k_fuse, .{ n_q_heads, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&q_args), sig);
    try waitDispatch(device, q, sig);

    const fused_gpu = try alloc.alloc(u16, o_len);
    defer alloc.free(fused_gpu);
    try device.copyD2H(std.mem.sliceAsBytes(fused_gpu), b_fused, 0);

    var fuse_err: f32 = 0.0;
    for (0..o_len) |i| {
        const d = @abs(f16BitsToF32(fused_cpu[i]) - f16BitsToF32(fused_gpu[i]));
        if (!std.math.isFinite(d)) return error.FwFuseParityExceeded;
        if (d > fuse_err) fuse_err = d;
    }
    if (empty_tier1_passthrough) {
        if (!std.mem.eql(u16, exact_buf, fused_gpu)) return error.EmptyTier1PassthroughFailed;
    }
    if (fuse_err > 1e-2) return error.FwFuseParityExceeded;

    if (!empty_tier1_passthrough and n_tokens == 1 and n_kv_heads == 1 and n_q_heads == 1) {
        var needle_err: f32 = 0.0;
        for (0..d_v) |j| {
            needle_err = @max(needle_err, @abs(f16BitsToF32(v_buf[j]) - f16BitsToF32(fused_gpu[j])));
        }
        if (needle_err > 2e-2) return error.NeedleRecallFailed;
    }

    return .{ .delta_err = delta_err, .fuse_err = fuse_err };
}

fn runFwKvBlockParity(
    alloc: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k_delta_kv: hal.KernelDesc,
    block_idx: u32,
    n_tokens: u32,
    n_kv_heads: u32,
    d_k: u32,
    d_v: u32,
    kv_mode: u32,
    gamma: f32,
    eta: f32,
    trust_max: f32,
    seed_val: u64,
) !f32 {
    return runFwKvBlockParityEx(
        alloc,
        device,
        dev_idx,
        q,
        sig,
        k_delta_kv,
        block_idx,
        n_tokens,
        n_kv_heads,
        d_k,
        d_v,
        kv_mode,
        false,
        gamma,
        eta,
        trust_max,
        seed_val,
    );
}

fn runFwKvBlockParityEx(
    alloc: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k_delta_kv: hal.KernelDesc,
    block_idx: u32,
    n_tokens: u32,
    n_kv_heads: u32,
    d_k: u32,
    d_v: u32,
    kv_mode: u32,
    separate_v_pool: bool,
    gamma: f32,
    eta: f32,
    trust_max: f32,
    seed_val: u64,
) !f32 {
    var seed = seed_val;
    const eps: f32 = 1e-6;
    const block_size: u32 = kv_o1.KV_BLOCK_SIZE;
    const n_blks: usize = @as(usize, block_idx) + 2;
    const is_planar_sym = (kv_mode == kv_o1.KV_MODE_INT8_PLANAR_SYM);
    const k_groups: usize = d_k / 32;
    const v_groups: usize = d_v / 32;
    const k_rec_bytes: usize = if (kv_mode == kv_o1.KV_MODE_FP16) d_k * 2 else if (is_planar_sym) d_k else d_k + k_groups * 4;
    const v_rec_bytes: usize = if (kv_mode == kv_o1.KV_MODE_FP16) d_v * 2 else if (is_planar_sym) d_v else d_v + v_groups * 4;
    const pool_recs: usize = @as(usize, n_kv_heads) * block_size;
    const k_data_bytes: usize = pool_recs * k_rec_bytes;
    const v_data_bytes: usize = pool_recs * v_rec_bytes;
    const k_pool_bytes: usize = if (is_planar_sym) k_data_bytes + pool_recs * k_groups * 2 else k_data_bytes;
    const v_pool_bytes: usize = if (is_planar_sym) v_data_bytes + pool_recs * v_groups * 2 else v_data_bytes;
    const blk_bytes: usize = k_pool_bytes + v_pool_bytes;

    const kv_pool = try alloc.alloc(u8, n_blks * (if (separate_v_pool) k_pool_bytes else blk_bytes));
    defer alloc.free(kv_pool);
    const v_pool: ?[]u8 = if (separate_v_pool) try alloc.alloc(u8, n_blks * v_pool_bytes) else null;
    defer if (v_pool) |vp| alloc.free(vp);
    @memset(kv_pool, 0x5A); // sentinel in neighboring blocks
    if (v_pool) |vp| @memset(vp, 0xA5);

    const k_tmp = try alloc.alloc(u16, d_k);
    defer alloc.free(k_tmp);
    const v_tmp = try alloc.alloc(u16, d_v);
    defer alloc.free(v_tmp);

    const k_blk_base = @as(usize, block_idx) * (if (separate_v_pool) k_pool_bytes else blk_bytes);
    const v_blk_base = if (separate_v_pool) @as(usize, block_idx) * v_pool_bytes else k_blk_base + k_pool_bytes;
    const v_dst_buf: []u8 = v_pool orelse kv_pool;
    for (0..n_kv_heads) |h| {
        for (0..n_tokens) |t| {
            for (k_tmp) |*x| x.* = f32ToF16Bits(randUniform(&seed, -2.0, 2.0));
            for (v_tmp) |*x| x.* = f32ToF16Bits(randUniform(&seed, -1.5, 1.5));
            const row = h * block_size + t;
            const k_dst = kv_pool[k_blk_base + row * k_rec_bytes ..][0..k_rec_bytes];
            const v_dst = v_dst_buf[v_blk_base + row * v_rec_bytes ..][0..v_rec_bytes];
            if (kv_mode == kv_o1.KV_MODE_FP16) {
                @memcpy(k_dst, std.mem.sliceAsBytes(k_tmp));
                @memcpy(v_dst, std.mem.sliceAsBytes(v_tmp));
            } else if (is_planar_sym) {
                const k_sc = kv_pool[k_blk_base + k_data_bytes + row * k_groups * 2 ..][0 .. k_groups * 2];
                const v_sc = v_dst_buf[v_blk_base + v_data_bytes + row * v_groups * 2 ..][0 .. v_groups * 2];
                kv_o1.quantizeInt8PlanarSymF16(k_tmp, k_dst, k_sc);
                kv_o1.quantizeInt8PlanarSymF16(v_tmp, v_dst, v_sc);
            } else {
                kv_o1.quantizeInt8Per32AffineF16(k_tmp, k_dst);
                kv_o1.quantizeInt8Per32AffineF16(v_tmp, v_dst);
            }
        }
    }

    const s_len = @as(usize, n_kv_heads) * d_k * d_v;
    const z_len = @as(usize, n_kv_heads) * d_k;
    const e_len = @as(usize, n_tokens) * n_kv_heads;
    const s_cpu = try alloc.alloc(f32, s_len);
    defer alloc.free(s_cpu);
    const z_cpu = try alloc.alloc(f32, z_len);
    defer alloc.free(z_cpu);
    const er_cpu = try alloc.alloc(f32, e_len);
    defer alloc.free(er_cpu);
    @memset(s_cpu, 0.0);
    @memset(z_cpu, 0.0);
    @memset(er_cpu, 0.0);

    kv_o1.fwDeltaUpdateKvBlockExCpu(
        kv_pool,
        v_pool,
        block_idx,
        n_tokens,
        block_size,
        n_kv_heads,
        d_k,
        d_v,
        kv_mode,
        s_cpu,
        z_cpu,
        er_cpu,
        gamma,
        eta,
        trust_max,
        eps,
    );

    const b_pool = try allocAndUpload(device, dev_idx, kv_pool);
    defer device.freeMem(b_pool);
    const b_v_pool: ?hal.GpuBuf = if (v_pool) |vp| try allocAndUpload(device, dev_idx, vp) else null;
    defer if (b_v_pool) |bp| device.freeMem(bp);
    const s_zero = try alloc.alloc(f32, s_len);
    defer alloc.free(s_zero);
    const z_zero = try alloc.alloc(f32, z_len);
    defer alloc.free(z_zero);
    @memset(s_zero, 0.0);
    @memset(z_zero, 0.0);
    const b_s = try allocAndUpload(device, dev_idx, std.mem.sliceAsBytes(s_zero));
    defer device.freeMem(b_s);
    const b_z = try allocAndUpload(device, dev_idx, std.mem.sliceAsBytes(z_zero));
    defer device.freeMem(b_z);
    const b_er = try device.allocMem(dev_idx, @max(e_len * 4, 64), .device_cached);
    defer device.freeMem(b_er);

    const args = kv_o1.FwDeltaKvBlockArgs{
        .kv_pool_va = b_pool.va,
        .state_s_va = b_s.va,
        .norm_z_va = b_z.va,
        .err_ratio_va = b_er.va,
        .v_pool_va = if (b_v_pool) |bp| bp.va else 0,
        .block_idx = block_idx,
        .n_tokens = n_tokens,
        .block_size = block_size,
        .n_kv_heads = n_kv_heads,
        .d_k = d_k,
        .d_v = d_v,
        .kv_mode = kv_mode,
        .gamma = gamma,
        .eta = eta,
        .trust_max_norm = trust_max,
        .eps = eps,
        .flags = 0,
    };
    try device.submitKernel(q, k_delta_kv, .{ n_kv_heads, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), sig);
    try waitDispatch(device, q, sig);

    const s_gpu = try alloc.alloc(f32, s_len);
    defer alloc.free(s_gpu);
    const z_gpu = try alloc.alloc(f32, z_len);
    defer alloc.free(z_gpu);
    const er_gpu = try alloc.alloc(f32, e_len);
    defer alloc.free(er_gpu);
    try device.copyD2H(std.mem.sliceAsBytes(s_gpu), b_s, 0);
    try device.copyD2H(std.mem.sliceAsBytes(z_gpu), b_z, 0);
    try device.copyD2H(std.mem.sliceAsBytes(er_gpu), b_er, 0);

    var max_err = @max(maxAbsDiffSlice(s_cpu, s_gpu), maxAbsDiffSlice(z_cpu, z_gpu));
    max_err = @max(max_err, maxAbsDiffSlice(er_cpu, er_gpu));
    if (max_err > 1e-3) return error.FwDeltaKvBlockParityExceeded;
    return max_err;
}

fn runCpuLongContextChecks(alloc: std.mem.Allocator) !struct { flat_bytes: usize, norm_262k: f64 } {
    const cfg = kv_o1.KvO1Config{
        .num_layers = 1,
        .num_kv_heads = 1,
        .head_dim_k = 32,
        .head_dim_v = 32,
        .sink_tokens = 4,
        .recent_window = 16,
        .salience_cap = 8,
        .salience_pin_threshold = 2.0,
        .gamma = 0.999,
        .eta = 0.5,
        .trust_max_norm = 2.0,
        .spill_eviction_pressure_threshold = 0.5,
    };
    var cache = try kv_o1.KvO1Cache.init(alloc, cfg);
    defer cache.deinit();
    const bytes_0 = cache.totalAllocatedBytes();
    var k: [32]u16 = undefined;
    var v: [32]u16 = undefined;
    var seed: u64 = 0x1234_5678_9ABC_DEF0;
    const needle_pos: u64 = 5000;
    for (0..262144) |t| {
        for (&k) |*x| x.* = f32ToF16Bits(randUniform(&seed, -1.0, 1.0));
        for (&v) |*x| x.* = f32ToF16Bits(randUniform(&seed, -1.0, 1.0));
        const sal: f32 = if (t == needle_pos) 8.5 else 0.2;
        _ = cache.appendToken(@intCast(t % 32768), sal, &k, &v);
        if (t == 4095 and cache.totalAllocatedBytes() != bytes_0) return error.MemoryNotFlat;
    }
    if (cache.totalAllocatedBytes() != bytes_0) return error.MemoryNotFlat;
    if (!cache.containsTokenPos(needle_pos)) return error.NeedleDropped;
    const norm = cache.fastWeightFrobNorm();
    if (!std.math.isFinite(norm) or norm <= 0.0 or norm > 200.0) return error.FastWeightNormUnbounded;

    // Verify spill escalation & snapshot round-trip.
    cache.spill_guard.recordEvictedSalient(100, cfg);
    cache.spill_guard.recordEvictedSalient(101, cfg);
    cache.spill_guard.recordEvictedSalient(102, cfg);
    cache.spill_guard.recordEvictedSalient(103, cfg);
    const esc = cache.spill_guard.evaluateEscalation(cfg, 262144);
    if (esc.decision != .spill_to_pager) return error.SpillGuardDidNotEscalate;
    const snap = try cache.serializeSnapshot(alloc, 0xCAFE_0123, 262144);
    defer alloc.free(snap);
    var restored = try kv_o1.KvO1Cache.init(alloc, cfg);
    defer restored.deinit();
    _ = try restored.deserializeSnapshot(snap, 0xCAFE_0123);
    if (!restored.containsTokenPos(needle_pos)) return error.SnapshotRestoreFailed;

    return .{ .flat_bytes = bytes_0, .norm_262k = norm };
}

pub const CliOptions = struct {
    mod_path: ?[]const u8 = null,
    gpu_idx: ?u32 = null,
    cpu_only: bool = false,
};

pub fn parseCliArgs(args: []const []const u8) !CliOptions {
    var opts: CliOptions = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--module")) {
            i += 1;
            if (i >= args.len or args[i].len == 0) return error.MissingModulePath;
            opts.mod_path = args[i];
        } else if (std.mem.eql(u8, arg, "--gpu")) {
            i += 1;
            if (i >= args.len or args[i].len == 0) return error.MissingGpuIndex;
            opts.gpu_idx = std.fmt.parseInt(u32, args[i], 10) catch return error.InvalidGpuIndex;
        } else if (std.mem.eql(u8, arg, "--cpu-only")) {
            opts.cpu_only = true;
        } else {
            return error.UnknownArg;
        }
    }
    if (!opts.cpu_only and opts.gpu_idx == null) return error.MissingRequiredGpuFlag;
    return opts;
}

pub fn validateGpuIndex(gpu_idx: u32, device_count: u32) !void {
    if (device_count == 0 or gpu_idx >= device_count) return error.InvalidGpu;
}

pub fn stripGfxFeatureSuffix(raw: []const u8) []const u8 {
    if (std.mem.indexOfScalar(u8, raw, ':')) |idx| return raw[0..idx];
    return raw;
}

pub fn exactGfxArchName(gfx_target: u32, buf: *[16]u8) ?[]const u8 {
    const major = gfx_target / 10000;
    const minor = (gfx_target / 100) % 100;
    const step = gfx_target % 100;
    if ((major != 10 and major != 11) or minor >= 10 or step >= 10) return null;
    return std.fmt.bufPrint(buf, "gfx{d}{d}{d}", .{ major, minor, step }) catch null;
}

pub fn baseArchForName(arch_name: []const u8) ?[]const u8 {
    const clean = stripGfxFeatureSuffix(arch_name);
    if (std.mem.startsWith(u8, clean, "gfx110")) return "gfx1100";
    if (std.mem.startsWith(u8, clean, "gfx103")) return "gfx1030";
    if (std.mem.startsWith(u8, clean, "gfx101")) return "gfx1011";
    return null;
}

pub const ModuleCandidates = struct {
    paths: [3][]const u8 = .{ "", "", "" },
    len: usize = 0,

    pub fn slice(self: *const ModuleCandidates) []const []const u8 {
        return self.paths[0..self.len];
    }

    fn push(self: *ModuleCandidates, p: []const u8) void {
        if (self.len >= self.paths.len) return;
        for (self.paths[0..self.len]) |existing| {
            if (std.mem.eql(u8, existing, p)) return;
        }
        self.paths[self.len] = p;
        self.len += 1;
    }
};

pub fn defaultModuleCandidatesForArchName(
    is_metal: bool,
    exact_arch_raw: ?[]const u8,
    exact_buf: *[128]u8,
    base_buf: *[128]u8,
) ModuleCandidates {
    var out: ModuleCandidates = .{};
    if (is_metal) {
        out.push("zig-out/metallib/kv_o1_metal.metallib");
        return out;
    }
    if (exact_arch_raw) |raw| {
        const exact = stripGfxFeatureSuffix(raw);
        if (exact.len > 0) {
            if (std.fmt.bufPrint(exact_buf, "zig-out/hsaco/{s}/kv_o1_kir.hsaco", .{exact})) |p| {
                out.push(p);
            } else |_| {}
            if (baseArchForName(exact)) |base| {
                if (!std.mem.eql(u8, base, exact)) {
                    if (std.fmt.bufPrint(base_buf, "zig-out/hsaco/{s}/kv_o1_kir.hsaco", .{base})) |p| {
                        out.push(p);
                    } else |_| {}
                }
            }
        }
    }
    out.push("zig-out/hsaco/kv_o1_kir.hsaco");
    return out;
}

pub fn defaultModuleCandidates(
    is_metal: bool,
    gfx_target: u32,
    arch_buf: *[16]u8,
    exact_buf: *[128]u8,
    base_buf: *[128]u8,
) ModuleCandidates {
    const exact = if (is_metal) null else exactGfxArchName(gfx_target, arch_buf);
    return defaultModuleCandidatesForArchName(is_metal, exact, exact_buf, base_buf);
}

fn readDefaultOrExplicitModule(
    io: std.Io,
    alloc: std.mem.Allocator,
    explicit_path: ?[]const u8,
    is_metal: bool,
    gfx_target: u32,
) ![]u8 {
    if (explicit_path) |p| {
        return std.Io.Dir.cwd().readFileAlloc(io, p, alloc, .limited(64 * 1024 * 1024));
    }
    var arch_buf: [16]u8 = undefined;
    var exact_buf: [128]u8 = undefined;
    var base_buf: [128]u8 = undefined;
    const cands = defaultModuleCandidates(is_metal, gfx_target, &arch_buf, &exact_buf, &base_buf);
    var last_err: anyerror = error.FileNotFound;
    for (cands.slice()) |cand| {
        return std.Io.Dir.cwd().readFileAlloc(io, cand, alloc, .limited(64 * 1024 * 1024)) catch |err| {
            if (err == error.FileNotFound) {
                last_err = err;
                continue;
            }
            return err;
        };
    }
    return last_err;
}

pub fn main(init: std.process.Init) !u8 {
    const alloc = init.gpa;
    const io = init.io;

    var stdout_buf: [4096]u8 = undefined;
    var stdout_w = std.Io.File.stdout().writerStreaming(io, &stdout_buf);
    const out = &stdout_w.interface;
    defer out.flush() catch {};

    var stderr_buf: [1024]u8 = undefined;
    var stderr_w = std.Io.File.stderr().writerStreaming(io, &stderr_buf);
    const err_out = &stderr_w.interface;
    defer err_out.flush() catch {};

    var arg_list: std.ArrayList([]const u8) = .empty;
    defer arg_list.deinit(alloc);
    var it = std.process.Args.iterate(init.minimal.args);
    _ = it.next();
    while (it.next()) |arg| try arg_list.append(alloc, arg);

    const opts = parseCliArgs(arg_list.items) catch |err| {
        try err_out.print(
            "kv-o1-smoke: invalid arguments ({s})\nusage: kv-o1-smoke --gpu <idx> [--module <path>] | --cpu-only\n",
            .{@errorName(err)},
        );
        return 2;
    };

    const cpu_stats = try runCpuLongContextChecks(alloc);
    try out.print("kv-o1-smoke CPU 262K: PASS flat_bytes={d} fw_norm={d:.4}\n", .{ cpu_stats.flat_bytes, cpu_stats.norm_262k });

    if (opts.cpu_only or (!use_metal and !use_kfd)) {
        try out.writeAll("kv-o1-smoke GPU: SKIPPED\n");
        return 0;
    }

    const gpu_idx = opts.gpu_idx orelse {
        try err_out.writeAll("kv-o1-smoke: missing required --gpu <idx> (pass --cpu-only to skip GPU)\n");
        return 2;
    };

    var device: hal.DeviceHAL = undefined;
    var backend_name: []const u8 = "unknown";
    var dev_label: []const u8 = "unknown";
    if (comptime use_metal) {
        const m = try metal_hal.MetalHal.create(alloc);
        device = m.halHandle();
        backend_name = "metal";
        dev_label = m.deviceName();
    } else if (comptime use_kfd) {
        const k = try kfd_aql.KfdAql.create(alloc);
        device = k.halHandle();
        backend_name = "kfd_aql";
        dev_label = "amd_rdna";
    }
    defer device.deinit();

    const gpus = [_]u32{gpu_idx};
    const topo = device.initDevices(&gpus) catch |err| {
        if (err == error.InvalidGpu) {
            try err_out.print("kv-o1-smoke: invalid --gpu {d} (out of range or unavailable on {s})\n", .{ gpu_idx, backend_name });
            return 2;
        }
        return err;
    };
    try validateGpuIndex(0, topo.num_gpus);
    const dev_idx = topo.gpus[0].dev_idx;
    const mod_bytes = try readDefaultOrExplicitModule(io, alloc, opts.mod_path, use_metal, topo.gpus[0].gfx_target);
    defer alloc.free(mod_bytes);
    const mod = try device.loadHsaco(dev_idx, mod_bytes);
    const k_sal = try device.getKernel(mod, "hix2_kvo1_salience_score_f32");
    const k_delta = try device.getKernel(mod, "hix2_kvo1_fw_delta_update_f16");
    const k_delta_kv = try device.getKernel(mod, "hix2_kvo1_fw_delta_update_kv_block");
    const k_fuse = try device.getKernel(mod, "hix2_kvo1_fw_query_fuse_f16");
    const q = try device.createQueue(dev_idx, .normal);
    defer device.destroyQueue(q);
    var sig = try device.allocSignal(dev_idx);
    defer device.freeSignal(dev_idx, sig);

    const sal_err_1 = try runSalienceParity(alloc, device, dev_idx, q, &sig, k_sal, 1, 4096, 4096, false, false, 11);
    const sal_err_b = try runSalienceParity(alloc, device, dev_idx, q, &sig, k_sal, 4, 517, 544, true, true, 22);
    const fw_128 = try runFwParity(alloc, device, dev_idx, q, &sig, k_delta, k_fuse, 12, 8, 2, 128, 128, 0.995, 0.6, 1.5, false, 33);
    const fw_256 = try runFwParity(alloc, device, dev_idx, q, &sig, k_delta, k_fuse, 4, 4, 2, 256, 256, 0.99, 0.8, 0.8, false, 44);
    const fw_empty = try runFwParity(alloc, device, dev_idx, q, &sig, k_delta, k_fuse, 1, 4, 2, 128, 128, 1.0, 1.0, 100.0, true, 55);
    const fw_needle = try runFwParity(alloc, device, dev_idx, q, &sig, k_delta, k_fuse, 1, 1, 1, 128, 128, 1.0, 1.0, 100.0, false, 66);
    const kvb_f16_128 = try runFwKvBlockParity(alloc, device, dev_idx, q, &sig, k_delta_kv, 2, 16, 2, 128, 128, kv_o1.KV_MODE_FP16, 0.995, 0.6, 1.5, 77);
    const kvb_i8_128 = try runFwKvBlockParity(alloc, device, dev_idx, q, &sig, k_delta_kv, 2, 16, 2, 128, 128, kv_o1.KV_MODE_INT8_PER32, 0.995, 0.6, 1.5, 88);
    const kvb_i8_256 = try runFwKvBlockParity(alloc, device, dev_idx, q, &sig, k_delta_kv, 1, 7, 2, 256, 256, kv_o1.KV_MODE_INT8_PER32, 0.99, 0.8, 0.8, 99);
    const kvb_m5_f16_sep = try runFwKvBlockParityEx(alloc, device, dev_idx, q, &sig, k_delta_kv, 2, 16, 1, 256, 256, kv_o1.KV_MODE_FP16, true, 0.995, 0.6, 1.5, 111);
    const kvb_m5_ps_int = try runFwKvBlockParityEx(alloc, device, dev_idx, q, &sig, k_delta_kv, 2, 16, 1, 256, 256, kv_o1.KV_MODE_INT8_PLANAR_SYM, false, 0.995, 0.6, 1.5, 122);
    const kvb_m5_ps_sep = try runFwKvBlockParityEx(alloc, device, dev_idx, q, &sig, k_delta_kv, 1, 13, 1, 256, 256, kv_o1.KV_MODE_INT8_PLANAR_SYM, true, 0.99, 0.8, 0.8, 133);

    try out.print(
        "kv-o1-smoke GPU ({s} / {s} / gpu={d}): PASS sal1={e:.2} salB={e:.2} d128=({e:.2},{e:.2}) d256=({e:.2},{e:.2}) empty={e:.2} needle={e:.2} kvb_f16_128={e:.2} kvb_i8_128={e:.2} kvb_i8_256={e:.2} m5_f16_sep={e:.2} m5_ps_int={e:.2} m5_ps_sep={e:.2}\n",
        .{
            backend_name,
            dev_label,
            gpu_idx,
            sal_err_1,
            sal_err_b,
            fw_128.delta_err,
            fw_128.fuse_err,
            fw_256.delta_err,
            fw_256.fuse_err,
            fw_empty.fuse_err,
            fw_needle.fuse_err,
            kvb_f16_128,
            kvb_i8_128,
            kvb_i8_256,
            kvb_m5_f16_sep,
            kvb_m5_ps_int,
            kvb_m5_ps_sep,
        },
    );
    return 0;
}

test "kv-o1-smoke CLI --gpu parsing and validation" {
    try std.testing.expectError(error.MissingRequiredGpuFlag, parseCliArgs(&.{}));
    try std.testing.expectError(error.MissingRequiredGpuFlag, parseCliArgs(&.{ "--module", "foo.hsaco" }));

    const ok_cpu_only = try parseCliArgs(&.{"--cpu-only"});
    try std.testing.expectEqual(@as(?u32, null), ok_cpu_only.gpu_idx);
    try std.testing.expectEqual(@as(?[]const u8, null), ok_cpu_only.mod_path);
    try std.testing.expect(ok_cpu_only.cpu_only);

    const ok_explicit = try parseCliArgs(&.{ "--gpu", "3", "--module", "foo.hsaco" });
    try std.testing.expectEqual(@as(?u32, 3), ok_explicit.gpu_idx);
    try std.testing.expectEqualStrings("foo.hsaco", ok_explicit.mod_path.?);
    try std.testing.expect(!ok_explicit.cpu_only);

    try std.testing.expectError(error.MissingGpuIndex, parseCliArgs(&.{"--gpu"}));
    try std.testing.expectError(error.MissingGpuIndex, parseCliArgs(&.{ "--gpu", "" }));
    try std.testing.expectError(error.InvalidGpuIndex, parseCliArgs(&.{ "--gpu", "-1" }));
    try std.testing.expectError(error.InvalidGpuIndex, parseCliArgs(&.{ "--gpu", "abc" }));
    try std.testing.expectError(error.MissingModulePath, parseCliArgs(&.{"--module"}));
    try std.testing.expectError(error.UnknownArg, parseCliArgs(&.{"extra"}));

    try validateGpuIndex(0, 4);
    try validateGpuIndex(3, 4);
    try std.testing.expectError(error.InvalidGpu, validateGpuIndex(4, 4));
    try std.testing.expectError(error.InvalidGpu, validateGpuIndex(0, 0));
}

test "kv-o1-smoke default module resolution supports exact, base, and single-arch HSACO" {
    var arch_buf: [16]u8 = undefined;
    var exact_buf: [128]u8 = undefined;
    var base_buf: [128]u8 = undefined;

    const metal_c = defaultModuleCandidates(true, hal.METAL_GFX_TARGET, &arch_buf, &exact_buf, &base_buf);
    try std.testing.expectEqual(@as(usize, 1), metal_c.len);
    try std.testing.expectEqualStrings("zig-out/metallib/kv_o1_metal.metallib", metal_c.slice()[0]);

    const r1_c = defaultModuleCandidates(false, 100101, &arch_buf, &exact_buf, &base_buf);
    try std.testing.expectEqual(@as(usize, 2), r1_c.len);
    try std.testing.expectEqualStrings("zig-out/hsaco/gfx1011/kv_o1_kir.hsaco", r1_c.slice()[0]);
    try std.testing.expectEqualStrings("zig-out/hsaco/kv_o1_kir.hsaco", r1_c.slice()[1]);

    const r2_c = defaultModuleCandidates(false, 100300, &arch_buf, &exact_buf, &base_buf);
    try std.testing.expectEqual(@as(usize, 2), r2_c.len);
    try std.testing.expectEqualStrings("zig-out/hsaco/gfx1030/kv_o1_kir.hsaco", r2_c.slice()[0]);
    try std.testing.expectEqualStrings("zig-out/hsaco/kv_o1_kir.hsaco", r2_c.slice()[1]);

    // Non-base targets try exact dir -> base arch dir -> flat single-arch fallback.
    const r2_1031 = defaultModuleCandidates(false, 100301, &arch_buf, &exact_buf, &base_buf);
    try std.testing.expectEqual(@as(usize, 3), r2_1031.len);
    try std.testing.expectEqualStrings("zig-out/hsaco/gfx1031/kv_o1_kir.hsaco", r2_1031.slice()[0]);
    try std.testing.expectEqualStrings("zig-out/hsaco/gfx1030/kv_o1_kir.hsaco", r2_1031.slice()[1]);
    try std.testing.expectEqualStrings("zig-out/hsaco/kv_o1_kir.hsaco", r2_1031.slice()[2]);

    const r3_1101 = defaultModuleCandidates(false, 110001, &arch_buf, &exact_buf, &base_buf);
    try std.testing.expectEqual(@as(usize, 3), r3_1101.len);
    try std.testing.expectEqualStrings("zig-out/hsaco/gfx1101/kv_o1_kir.hsaco", r3_1101.slice()[0]);
    try std.testing.expectEqualStrings("zig-out/hsaco/gfx1100/kv_o1_kir.hsaco", r3_1101.slice()[1]);
    try std.testing.expectEqualStrings("zig-out/hsaco/kv_o1_kir.hsaco", r3_1101.slice()[2]);

    // Feature suffixes (:xnack-, :sramecc-) are stripped cleanly before path lookup.
    const suffixed = defaultModuleCandidatesForArchName(false, "gfx1031:sramecc-:xnack-", &exact_buf, &base_buf);
    try std.testing.expectEqual(@as(usize, 3), suffixed.len);
    try std.testing.expectEqualStrings("zig-out/hsaco/gfx1031/kv_o1_kir.hsaco", suffixed.slice()[0]);
    try std.testing.expectEqualStrings("zig-out/hsaco/gfx1030/kv_o1_kir.hsaco", suffixed.slice()[1]);
    try std.testing.expectEqualStrings("zig-out/hsaco/kv_o1_kir.hsaco", suffixed.slice()[2]);

    const unk_c = defaultModuleCandidates(false, 0, &arch_buf, &exact_buf, &base_buf);
    try std.testing.expectEqual(@as(usize, 1), unk_c.len);
    try std.testing.expectEqualStrings("zig-out/hsaco/kv_o1_kir.hsaco", unk_c.slice()[0]);
}
