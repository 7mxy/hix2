//! Verification suite for Mistral-5-Nano Pixtral Vision + VCN HW JPEG DMA-BUF (`test mistral5-vision`).
//!
//! Covers:
//!   1. Pixtral grid sizing & `[IMG]` / `[IMG_BREAK]` / `[IMG_END]` row-break token expansion.
//!   2. Standalone GPU Pixtral ViT (`head_dim=128`, non-square `56x84` -> `4x6` grid) + 2D complex-pair
//!      RoPE + SwiGLU + `pre_mm_norm` + `[D,2,2]` `patch_merger` + `gelu_tanh` adapter vs FP64 CPU oracle.
//!   3. VCN HW JPEG DMA-BUF (`VcnVisionPool`) + AQL graph capture/replay + `y_va`/`uv_va` patching
//!      vs CPU baseline JPEG RGB parity (`cos >= 0.999`).
//!   4. End-to-end synthetic vision pack + `Mistral5Engine` multimodal enqueue/prefill + text-only rejection.
const std = @import("std");
const linux = std.os.linux;
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const vcn = @import("../../hal/vcn.zig");
const model_config = @import("../../loader/model_config.zig");
const mm = @import("../../server/multimodal_decode.zig");
const st_dir = @import("../../loader/safetensors_dir.zig");
const vcn_pool_mod = @import("../vcn_vision_pool.zig");
const m5_pack = @import("pack.zig");
const m5_vision = @import("vision.zig");
const m5_weights = @import("weights.zig");
const m5_engine = @import("engine.zig");

fn f32ToF16Bits(x: f32) u16 {
    return @bitCast(@as(f16, @floatCast(x)));
}

fn f16BitsToF64(bits: u16) f64 {
    return @floatCast(@as(f16, @bitCast(bits)));
}

fn nowNs() i128 {
    var ts: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts);
    return @as(i128, ts.sec) * 1_000_000_000 + ts.nsec;
}

fn fillDeterministicF16(buf: []u16, seed_in: u64, scale: f32) void {
    var s = seed_in ^ 0x9E3779B97F4A7C15;
    for (buf) |*dst| {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const v: u32 = @truncate((s *% 0x2545F4914F6CDD1D) >> 40);
        const f: f32 = (@as(f32, @floatFromInt(v)) / @as(f32, 16777216.0) - 0.5) * 2.0 * scale;
        dst.* = f32ToF16Bits(f);
    }
}

fn fillPositiveF16(buf: []u16, seed_in: u64) void {
    var s = seed_in ^ 0x517CC1B727220A95;
    for (buf) |*dst| {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const v: u32 = @truncate((s *% 0x2545F4914F6CDD1D) >> 40);
        const f: f32 = 0.75 + (@as(f32, @floatFromInt(v)) / @as(f32, 16777216.0)) * 0.5;
        dst.* = f32ToF16Bits(f);
    }
}

const CosineStats = struct {
    cos: f64,
    rel_l2: f64,
    max_abs: f64,
};

fn compareF16Vec(got_bits: []const u16, ref_f64: []const f64) CosineStats {
    var dot: f64 = 0.0;
    var ng: f64 = 0.0;
    var nr: f64 = 0.0;
    var d2: f64 = 0.0;
    var max_abs: f64 = 0.0;
    for (got_bits, ref_f64) |gb, r| {
        const g = f16BitsToF64(gb);
        dot += g * r;
        ng += g * g;
        nr += r * r;
        const d = @abs(g - r);
        d2 += d * d;
        if (d > max_abs) max_abs = d;
    }
    const denom = @sqrt(ng) * @sqrt(nr);
    return .{
        .cos = if (denom > 0.0) dot / denom else 0.0,
        .rel_l2 = if (nr > 0.0) @sqrt(d2 / nr) else @sqrt(d2),
        .max_abs = max_abs,
    };
}

fn compareF16Pair(a: []const u16, b: []const u16) CosineStats {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    var d2: f64 = 0.0;
    var max_abs: f64 = 0.0;
    for (a, b) |ab, bb| {
        const va = f16BitsToF64(ab);
        const vb = f16BitsToF64(bb);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        const d = @abs(va - vb);
        d2 += d * d;
        if (d > max_abs) max_abs = d;
    }
    const denom = @sqrt(na) * @sqrt(nb);
    return .{
        .cos = if (denom > 0.0) dot / denom else 0.0,
        .rel_l2 = if (nb > 0.0) @sqrt(d2 / nb) else @sqrt(d2),
        .max_abs = max_abs,
    };
}

fn keysCubicWeightsF64(f: f64) [4]f64 {
    const a: f64 = -0.75;
    const x0 = 1.0 + f;
    const x1 = f;
    const x2 = 1.0 - f;
    const x3 = 2.0 - f;
    return .{
        ((a * x0 - 5.0 * a) * x0 + 8.0 * a) * x0 - 4.0 * a,
        ((a + 2.0) * x1 - (a + 3.0)) * x1 * x1 + 1.0,
        ((a + 2.0) * x2 - (a + 3.0)) * x2 * x2 + 1.0,
        ((a * x3 - 5.0 * a) * x3 + 8.0 * a) * x3 - 4.0 * a,
    };
}

fn cpuPreprocessPatchesF64(
    allocator: std.mem.Allocator,
    rgb: []const u8,
    src_w: u32,
    src_h: u32,
    cfg: m5_vision.Mistral5VisionConfig,
    grid: m5_vision.ImageGrid,
) ![]f64 {
    const dst_w = grid.dst_w;
    const dst_h = grid.dst_h;
    const tmp = try allocator.alloc(f64, @as(usize, src_h) * dst_w * 3);
    defer allocator.free(tmp);

    const sx_scale = @as(f64, @floatFromInt(src_w)) / @as(f64, @floatFromInt(dst_w));
    for (0..src_h) |sy| {
        for (0..dst_w) |dx| {
            const sxf = (@as(f64, @floatFromInt(dx)) + 0.5) * sx_scale - 0.5;
            const sx0: i32 = @intFromFloat(@floor(sxf));
            const w = keysCubicWeightsF64(sxf - @as(f64, @floatFromInt(sx0)));
            const max_x: i32 = @intCast(src_w - 1);
            const ix = [4]usize{
                @intCast(std.math.clamp(sx0 - 1, 0, max_x)),
                @intCast(std.math.clamp(sx0 + 0, 0, max_x)),
                @intCast(std.math.clamp(sx0 + 1, 0, max_x)),
                @intCast(std.math.clamp(sx0 + 2, 0, max_x)),
            };
            for (0..3) |c| {
                const row_off = sy * src_w * 3;
                var acc: f64 = 0.0;
                for (0..4) |t| {
                    acc += @as(f64, @floatFromInt(rgb[row_off + ix[t] * 3 + c])) * w[t];
                }
                tmp[(sy * dst_w + dx) * 3 + c] = acc;
            }
        }
    }

    const ps = cfg.patch_size;
    const pix_per_patch = ps * ps;
    const pk_pad = cfg.patchKPad();
    const patches = try allocator.alloc(f64, @as(usize, grid.n_patches) * pk_pad);
    @memset(patches, 0.0);

    const sy_scale = @as(f64, @floatFromInt(src_h)) / @as(f64, @floatFromInt(dst_h));
    const max_y: i32 = @intCast(src_h - 1);
    for (0..grid.n_patches) |p| {
        const py = p / grid.grid_w;
        const px = p % grid.grid_w;
        for (0..ps) |dy| {
            const oy = py * ps + dy;
            const syf = (@as(f64, @floatFromInt(oy)) + 0.5) * sy_scale - 0.5;
            const sy0: i32 = @intFromFloat(@floor(syf));
            const w = keysCubicWeightsF64(syf - @as(f64, @floatFromInt(sy0)));
            const iy = [4]usize{
                @intCast(std.math.clamp(sy0 - 1, 0, max_y)),
                @intCast(std.math.clamp(sy0 + 0, 0, max_y)),
                @intCast(std.math.clamp(sy0 + 1, 0, max_y)),
                @intCast(std.math.clamp(sy0 + 2, 0, max_y)),
            };
            for (0..ps) |dx| {
                const ox = px * ps + dx;
                const k_pix = dy * ps + dx;
                for (0..3) |c| {
                    var val: f64 = 0.0;
                    for (0..4) |t| {
                        val += tmp[(iy[t] * dst_w + ox) * 3 + c] * w[t];
                    }
                    const clamped = std.math.clamp(val, 0.0, 255.0);
                    const mean_c: f64 = m5_vision.PIXTRAL_MEAN[c];
                    const inv_std_c: f64 = m5_vision.PIXTRAL_INV_STD[c];
                    patches[p * pk_pad + c * pix_per_patch + k_pix] = (clamped / 255.0 - mean_c) * inv_std_c;
                }
            }
        }
    }
    return patches;
}

fn cpuRmsNormRowsF64(x: []f64, w_f16: []const u16, rows: usize, dim: usize, eps: f64) void {
    for (0..rows) |r| {
        const row = x[r * dim .. (r + 1) * dim];
        var sq: f64 = 0.0;
        for (row) |v| sq += v * v;
        const inv = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(dim)) + eps);
        for (row, 0..) |*v, d| {
            v.* = (v.* * inv) * f16BitsToF64(w_f16[d]);
        }
    }
}

fn cpuGemmF64(a: []const f64, w_f16: []const u16, out: []f64, m: usize, n: usize, k: usize) void {
    for (0..m) |r| {
        const a_row = a[r * k .. (r + 1) * k];
        for (0..n) |c| {
            const w_row = w_f16[c * k .. (c + 1) * k];
            var acc: f64 = 0.0;
            for (0..k) |j| {
                acc += a_row[j] * f16BitsToF64(w_row[j]);
            }
            out[r * n + c] = acc;
        }
    }
}

fn cpuOracleVitF64(
    allocator: std.mem.Allocator,
    cfg: m5_vision.Mistral5VisionConfig,
    grid: m5_vision.ImageGrid,
    rgb: []const u8,
    src_w: u32,
    src_h: u32,
    hw: m5_vision.Mistral5Vision.SyntheticHostWeights,
) ![]f64 {
    const patches = try cpuPreprocessPatchesF64(allocator, rgb, src_w, src_h, cfg, grid);
    defer allocator.free(patches);

    const m: usize = grid.n_patches;
    const vh: usize = cfg.hidden_size;
    const vi: usize = cfg.intermediate_size;
    const hl: usize = cfg.out_hidden_size;
    const nh: usize = cfg.num_heads;
    const hd: usize = cfg.head_dim;
    const eps: f64 = cfg.layer_norm_eps;

    const h = try allocator.alloc(f64, m * vh);
    defer allocator.free(h);
    const norm = try allocator.alloc(f64, m * vh);
    defer allocator.free(norm);
    const qkv = try allocator.alloc(f64, m * 3 * vh);
    defer allocator.free(qkv);
    const attn_out = try allocator.alloc(f64, m * vh);
    defer allocator.free(attn_out);
    const tmp_proj = try allocator.alloc(f64, m * vh);
    defer allocator.free(tmp_proj);
    const w13_out = try allocator.alloc(f64, m * 2 * vi);
    defer allocator.free(w13_out);
    const act = try allocator.alloc(f64, m * vi);
    defer allocator.free(act);
    const scores = try allocator.alloc(f64, m);
    defer allocator.free(scores);

    cpuGemmF64(patches, hw.patch_conv, h, m, vh, cfg.patchKPad());
    cpuRmsNormRowsF64(h, hw.ln_pre, m, vh, eps);

    const half_d = hd / 2;
    const quarter_d = half_d / 2;
    const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));

    for (hw.blocks) |blk| {
        @memcpy(norm, h);
        cpuRmsNormRowsF64(norm, blk.attn_norm, m, vh, eps);
        cpuGemmF64(norm, blk.wqkv, qkv, m, 3 * vh, vh);

        // Apply Mistral native complex-pair 2D RoPE on Q & K
        for (0..m) |p| {
            const py: f64 = @floatFromInt(p / grid.grid_w);
            const px: f64 = @floatFromInt(p % grid.grid_w);
            const row = qkv[p * 3 * vh .. (p + 1) * 3 * vh];
            for (0..nh) |head| {
                for (0..half_d) |k| {
                    const exp_idx: f64 = @floatFromInt(if (k < quarter_d) (4 * k) else (4 * (k - quarter_d) + 2));
                    const pos: f64 = if (k < quarter_d) py else px;
                    const inv_freq = std.math.pow(f64, @floatCast(cfg.rope_theta), -exp_idx / @as(f64, @floatFromInt(hd)));
                    const angle = pos * inv_freq;
                    const c = @cos(angle);
                    const s = @sin(angle);
                    const q_i = head * hd + 2 * k;
                    const k_i = vh + head * hd + 2 * k;
                    const qr = row[q_i];
                    const qi = row[q_i + 1];
                    row[q_i] = qr * c - qi * s;
                    row[q_i + 1] = qr * s + qi * c;
                    const kr = row[k_i];
                    const ki = row[k_i + 1];
                    row[k_i] = kr * c - ki * s;
                    row[k_i + 1] = kr * s + ki * c;
                }
            }
        }

        // Bidirectional multi-head self-attention
        @memset(attn_out, 0.0);
        for (0..nh) |head| {
            for (0..m) |qi| {
                const q_vec = qkv[qi * 3 * vh + head * hd ..][0..hd];
                var m_max: f64 = -std.math.inf(f64);
                for (0..m) |kj| {
                    const k_vec = qkv[kj * 3 * vh + vh + head * hd ..][0..hd];
                    var dot: f64 = 0.0;
                    for (0..hd) |d| dot += q_vec[d] * k_vec[d];
                    scores[kj] = dot * scale;
                    if (scores[kj] > m_max) m_max = scores[kj];
                }
                var sum_e: f64 = 0.0;
                for (0..m) |kj| {
                    scores[kj] = @exp(scores[kj] - m_max);
                    sum_e += scores[kj];
                }
                const o_vec = attn_out[qi * vh + head * hd ..][0..hd];
                for (0..m) |kj| {
                    const p_ij = scores[kj] / sum_e;
                    const v_vec = qkv[kj * 3 * vh + 2 * vh + head * hd ..][0..hd];
                    for (0..hd) |d| o_vec[d] += p_ij * v_vec[d];
                }
            }
        }

        cpuGemmF64(attn_out, blk.wo, tmp_proj, m, vh, vh);
        for (0..h.len) |i| h[i] += tmp_proj[i];

        @memcpy(norm, h);
        cpuRmsNormRowsF64(norm, blk.ffn_norm, m, vh, eps);
        cpuGemmF64(norm, blk.w13, w13_out, m, 2 * vi, vh);
        for (0..m) |r| {
            const g_row = w13_out[r * 2 * vi .. r * 2 * vi + vi];
            const u_row = w13_out[r * 2 * vi + vi .. (r + 1) * 2 * vi];
            for (0..vi) |j| {
                const g = g_row[j];
                act[r * vi + j] = (g / (1.0 + @exp(-g))) * u_row[j];
            }
        }
        cpuGemmF64(act, blk.w2, tmp_proj, m, vh, vi);
        for (0..h.len) |i| h[i] += tmp_proj[i];
    }

    if (hw.pre_mm_norm) |pmn| {
        cpuRmsNormRowsF64(h, pmn, m, vh, eps);
    }

    const n_merged: usize = grid.n_merged;
    const ms: usize = cfg.spatial_merge_size;
    const merge_in: usize = vh * ms * ms;
    const merged = try allocator.alloc(f64, n_merged * merge_in);
    defer allocator.free(merged);
    for (0..n_merged) |mt| {
        const py_m = mt / grid.tok_w;
        const px_m = mt % grid.tok_w;
        for (0..vh) |d| {
            for (0..ms) |my| {
                for (0..ms) |mx| {
                    const pr = (py_m * ms + my) * grid.grid_w + (px_m * ms + mx);
                    merged[mt * merge_in + d * ms * ms + my * ms + mx] = h[pr * vh + d];
                }
            }
        }
    }

    const merged_proj = try allocator.alloc(f64, n_merged * vh);
    defer allocator.free(merged_proj);
    cpuGemmF64(merged, hw.patch_merger, merged_proj, n_merged, vh, merge_in);

    const adp_hid = try allocator.alloc(f64, n_merged * hl);
    defer allocator.free(adp_hid);
    cpuGemmF64(merged_proj, hw.adapter_w_in, adp_hid, n_merged, hl, vh);
    for (adp_hid) |*v| {
        const x = v.*;
        const t = 0.7978845608028654 * (x + 0.044715 * x * x * x);
        v.* = 0.5 * x * (1.0 + std.math.tanh(t));
    }

    const out = try allocator.alloc(f64, n_merged * hl);
    cpuGemmF64(adp_hid, hw.adapter_w_out, out, n_merged, hl, hl);
    return out;
}

fn testSyntheticVitParity(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    dev_idx: u32,
    mem_kind: hal.MemKind,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    out: anytype,
) !void {
    const cfg = m5_vision.Mistral5VisionConfig{
        .hidden_size = 256,
        .intermediate_size = 512,
        .num_layers = 2,
        .num_heads = 2,
        .head_dim = 128,
        .out_hidden_size = 128,
        .patch_size = 14,
        .spatial_merge_size = 2,
        .max_image_size = 112,
        .layer_norm_eps = 1.0e-5,
        .rope_theta = 10_000.0,
        .projector_gelu_tanh = true,
        .has_pre_mm_norm = true,
    };
    const src_w: u32 = 84;
    const src_h: u32 = 56;
    const grid = try m5_vision.computeImageGrid(cfg, src_w, src_h);

    const rgb = try allocator.alloc(u8, @as(usize, src_w) * src_h * 3);
    defer allocator.free(rgb);
    for (0..src_h) |y| {
        for (0..src_w) |x| {
            const p = (y * src_w + x) * 3;
            rgb[p + 0] = @intCast((x * 13 + y * 5) & 255);
            rgb[p + 1] = @intCast((x * 7 + y * 19 + 40) & 255);
            rgb[p + 2] = @intCast((x * 3 + y * 29 + 90) & 255);
        }
    }

    const vh: usize = cfg.hidden_size;
    const vi: usize = cfg.intermediate_size;
    const hl: usize = cfg.out_hidden_size;

    const patch_conv = try allocator.alloc(u16, vh * cfg.patchKPad());
    defer allocator.free(patch_conv);
    fillDeterministicF16(patch_conv, 1, 0.04);

    const ln_pre = try allocator.alloc(u16, vh);
    defer allocator.free(ln_pre);
    fillPositiveF16(ln_pre, 2);

    const blks_hw = try allocator.alloc(m5_vision.Mistral5Vision.SyntheticBlockHostWeights, cfg.num_layers);
    defer {
        for (blks_hw) |b| {
            allocator.free(b.attn_norm);
            allocator.free(b.wqkv);
            allocator.free(b.wo);
            allocator.free(b.ffn_norm);
            allocator.free(b.w13);
            allocator.free(b.w2);
        }
        allocator.free(blks_hw);
    }
    for (blks_hw, 0..) |*b, li| {
        const an = try allocator.alloc(u16, vh);
        const wqkv = try allocator.alloc(u16, 3 * vh * vh);
        const wo = try allocator.alloc(u16, vh * vh);
        const fn_w = try allocator.alloc(u16, vh);
        const w13 = try allocator.alloc(u16, 2 * vi * vh);
        const w2 = try allocator.alloc(u16, vh * vi);
        fillPositiveF16(an, 10 + li * 10);
        fillDeterministicF16(wqkv, 11 + li * 10, 0.05);
        fillDeterministicF16(wo, 12 + li * 10, 0.05);
        fillPositiveF16(fn_w, 13 + li * 10);
        fillDeterministicF16(w13, 14 + li * 10, 0.04);
        fillDeterministicF16(w2, 15 + li * 10, 0.04);
        b.* = .{ .attn_norm = an, .wqkv = wqkv, .wo = wo, .ffn_norm = fn_w, .w13 = w13, .w2 = w2 };
    }

    const pre_mm_norm = try allocator.alloc(u16, vh);
    defer allocator.free(pre_mm_norm);
    fillPositiveF16(pre_mm_norm, 99);

    const patch_merger = try allocator.alloc(u16, vh * cfg.mergerInDim());
    defer allocator.free(patch_merger);
    fillDeterministicF16(patch_merger, 100, 0.03);

    const w_in = try allocator.alloc(u16, hl * vh);
    defer allocator.free(w_in);
    fillDeterministicF16(w_in, 101, 0.05);

    const w_out = try allocator.alloc(u16, hl * hl);
    defer allocator.free(w_out);
    fillDeterministicF16(w_out, 102, 0.05);

    const hw = m5_vision.Mistral5Vision.SyntheticHostWeights{
        .patch_conv = patch_conv,
        .ln_pre = ln_pre,
        .blocks = blks_hw,
        .pre_mm_norm = pre_mm_norm,
        .patch_merger = patch_merger,
        .adapter_w_in = w_in,
        .adapter_w_out = w_out,
    };

    const ref = try cpuOracleVitF64(allocator, cfg, grid, rgb, src_w, src_h, hw);
    defer allocator.free(ref);

    var vis = try m5_vision.Mistral5Vision.initSyntheticHost(allocator, io, device, dev_idx, mem_kind, q, sig, hsaco_dir, cfg, cfg.maxPatches(), hw);
    defer vis.deinit();

    const t0 = nowNs();
    _ = try vis.encodeImage(.{ .rgb_u8 = rgb }, src_w, src_h, grid);
    const t1 = nowNs();

    const got = try allocator.alloc(u16, @as(usize, grid.n_merged) * hl);
    defer allocator.free(got);
    try vis.readOutEmbeddings(grid.n_merged, std.mem.sliceAsBytes(got));

    const st = compareF16Vec(got, ref);
    const lat_ms = @as(f64, @floatFromInt(t1 - t0)) / 1e6;
    const pass = (st.cos >= 0.9999) and (st.rel_l2 <= 2e-2);
    try out.print("[{s}] mistral5_vit_oracle_hd128: grid={d}x{d} merged={d} cos={d:.6} rel_l2={d:.6} max_abs={d:.6} lat={d:.3}ms\n", .{
        if (pass) "PASS" else "FAIL",
        grid.grid_h,
        grid.grid_w,
        grid.n_merged,
        st.cos,
        st.rel_l2,
        st.max_abs,
        lat_ms,
    });
    if (!pass) return error.VerificationFailed;
}

fn testVcnDmaBufParity(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    dev_idx: u32,
    mem_kind: hal.MemKind,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    out: anytype,
) !void {
    if (dev_idx >= topo.num_gpus or topo.gpus[dev_idx].drm_render_minor == 0) {
        try out.print("[SKIP] mistral5_vision_vcn (no DRM render node for dev={d})\n", .{dev_idx});
        return;
    }
    var vctx = vcn.VcnContext.openForRenderMinor(allocator, topo.gpus[dev_idx].drm_render_minor) catch |err| {
        try out.print("[SKIP] mistral5_vision_vcn (VCN open unavailable: {s})\n", .{@errorName(err)});
        return;
    };
    defer vctx.deinit();
    if (!vctx.probe.hasHardwareJpeg()) {
        try out.print("[SKIP] mistral5_vision_vcn (device lacks hardware JPEG decode)\n", .{});
        return;
    }

    var pool = try vcn_pool_mod.VcnVisionPool.init(device, dev_idx);
    defer pool.deinit(&vctx, q);

    const cfg = m5_vision.Mistral5VisionConfig{
        .hidden_size = 256,
        .intermediate_size = 512,
        .num_layers = 1,
        .num_heads = 2,
        .head_dim = 128,
        .out_hidden_size = 128,
        .patch_size = 14,
        .spatial_merge_size = 2,
        .max_image_size = 224,
        .layer_norm_eps = 1.0e-5,
        .rope_theta = 10_000.0,
        .projector_gelu_tanh = true,
        .has_pre_mm_norm = true,
    };
    const vh: usize = cfg.hidden_size;
    const vi: usize = cfg.intermediate_size;
    const hl: usize = cfg.out_hidden_size;

    const patch_conv = try allocator.alloc(u16, vh * cfg.patchKPad());
    defer allocator.free(patch_conv);
    fillDeterministicF16(patch_conv, 201, 0.04);
    const ln_pre = try allocator.alloc(u16, vh);
    defer allocator.free(ln_pre);
    fillPositiveF16(ln_pre, 202);
    const an = try allocator.alloc(u16, vh);
    defer allocator.free(an);
    fillPositiveF16(an, 203);
    const wqkv = try allocator.alloc(u16, 3 * vh * vh);
    defer allocator.free(wqkv);
    fillDeterministicF16(wqkv, 204, 0.05);
    const wo = try allocator.alloc(u16, vh * vh);
    defer allocator.free(wo);
    fillDeterministicF16(wo, 205, 0.05);
    const fn_w = try allocator.alloc(u16, vh);
    defer allocator.free(fn_w);
    fillPositiveF16(fn_w, 206);
    const w13 = try allocator.alloc(u16, 2 * vi * vh);
    defer allocator.free(w13);
    fillDeterministicF16(w13, 207, 0.04);
    const w2 = try allocator.alloc(u16, vh * vi);
    defer allocator.free(w2);
    fillDeterministicF16(w2, 208, 0.04);
    const pre_mm_norm = try allocator.alloc(u16, vh);
    defer allocator.free(pre_mm_norm);
    fillPositiveF16(pre_mm_norm, 209);
    const patch_merger = try allocator.alloc(u16, vh * cfg.mergerInDim());
    defer allocator.free(patch_merger);
    fillDeterministicF16(patch_merger, 210, 0.03);
    const w_in = try allocator.alloc(u16, hl * vh);
    defer allocator.free(w_in);
    fillDeterministicF16(w_in, 211, 0.05);
    const w_out = try allocator.alloc(u16, hl * hl);
    defer allocator.free(w_out);
    fillDeterministicF16(w_out, 212, 0.05);

    const blks = [_]m5_vision.Mistral5Vision.SyntheticBlockHostWeights{.{
        .attn_norm = an,
        .wqkv = wqkv,
        .wo = wo,
        .ffn_norm = fn_w,
        .w13 = w13,
        .w2 = w2,
    }};
    const hw = m5_vision.Mistral5Vision.SyntheticHostWeights{
        .patch_conv = patch_conv,
        .ln_pre = ln_pre,
        .blocks = &blks,
        .pre_mm_norm = pre_mm_norm,
        .patch_merger = patch_merger,
        .adapter_w_in = w_in,
        .adapter_w_out = w_out,
    };

    var vis = try m5_vision.Mistral5Vision.initSyntheticHost(allocator, io, device, dev_idx, mem_kind, q, sig, hsaco_dir, cfg, cfg.maxPatches(), hw);
    defer vis.deinit();

    const jpg = try vcn.generateTestJpeg420(allocator, 112, 84, 1);
    defer allocator.free(jpg);
    const grid = try m5_vision.computeImageGrid(cfg, 112, 84);

    // 1) VCN DMA-BUF path (warmup capture + replay with slot ping-pong for y_va/uv_va patching)
    const t_vcn0 = nowNs();
    const job0 = try pool.submitJpeg(&vctx, q, 0, jpg);
    const frame0 = try pool.finishJpeg(&vctx, job0);
    const t_vcn1 = nowNs();
    _ = try vis.encodeImage(.{ .nv12_va = .{
        .y = frame0.y_va,
        .uv = frame0.uv_va,
        .y_pitch = frame0.y_pitch,
        .uv_pitch = frame0.uv_pitch,
        .is_gray = frame0.is_gray,
    } }, frame0.width, frame0.height, grid);
    try pool.markSlotGpuBusy(q, 0);
    const t_cap_end = nowNs();

    // Replay on slot 1 (distinct y_va/uv_va DMA-BUF addresses patched in-place into AQL graph)
    const job1 = try pool.submitJpeg(&vctx, q, 1, jpg);
    const frame1 = try pool.finishJpeg(&vctx, job1);
    const t_rep0 = nowNs();
    _ = try vis.encodeImage(.{ .nv12_va = .{
        .y = frame1.y_va,
        .uv = frame1.uv_va,
        .y_pitch = frame1.y_pitch,
        .uv_pitch = frame1.uv_pitch,
        .is_gray = frame1.is_gray,
    } }, frame1.width, frame1.height, grid);
    try pool.markSlotGpuBusy(q, 1);
    const t_rep1 = nowNs();

    const out_vcn = try allocator.alloc(u16, @as(usize, grid.n_merged) * hl);
    defer allocator.free(out_vcn);
    try vis.readOutEmbeddings(grid.n_merged, std.mem.sliceAsBytes(out_vcn));

    // 2) CPU JPEG -> RGB reference path
    const t_cpu0 = nowNs();
    var dec = try mm.decodeBaselineJpegRgb(allocator, jpg);
    defer dec.deinit();
    const t_cpu_dec = nowNs();
    _ = try vis.encodeImage(.{ .rgb_u8 = dec.rgb }, dec.width, dec.height, grid);
    const t_cpu_end = nowNs();

    const out_rgb = try allocator.alloc(u16, @as(usize, grid.n_merged) * hl);
    defer allocator.free(out_rgb);
    try vis.readOutEmbeddings(grid.n_merged, std.mem.sliceAsBytes(out_rgb));

    const st = compareF16Pair(out_vcn, out_rgb);
    const pass = (st.cos >= 0.999) and (vis.vit_graph_hits >= 1);
    try out.print("[{s}] mistral5_vision_vcn_dmabuf: cos={d:.6} rel_l2={d:.6} graph_hits={d} vcn_dec={d:.3}ms cap={d:.3}ms replay={d:.3}ms cpu_dec={d:.3}ms cpu_vit={d:.3}ms\n", .{
        if (pass) "PASS" else "FAIL",
        st.cos,
        st.rel_l2,
        vis.vit_graph_hits,
        @as(f64, @floatFromInt(t_vcn1 - t_vcn0)) / 1e6,
        @as(f64, @floatFromInt(t_cap_end - t_vcn1)) / 1e6,
        @as(f64, @floatFromInt(t_rep1 - t_rep0)) / 1e6,
        @as(f64, @floatFromInt(t_cpu_dec - t_cpu0)) / 1e6,
        @as(f64, @floatFromInt(t_cpu_end - t_cpu_dec)) / 1e6,
    });
    if (!pass) return error.VerificationFailed;
}

fn testSyntheticEngineMultimodal(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    gpu_list: []const u32,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const pid = linux.getpid();
    const base_tmp = try std.fmt.allocPrint(allocator, ".zig-cache/tmp_m5vis_{d}", .{pid});
    defer allocator.free(base_tmp);
    const dir_path = try std.fmt.allocPrint(allocator, "{s}/ckpt", .{base_tmp});
    defer allocator.free(dir_path);
    const pack_path = try std.fmt.allocPrint(allocator, "{s}/m5vis.hix2pack", .{base_tmp});
    defer allocator.free(pack_path);
    try std.Io.Dir.cwd().createDirPath(io, dir_path);
    defer std.Io.Dir.cwd().deleteTree(io, base_tmp) catch {};

    const cfg_json =
        \\{
        \\  "architectures": ["Mistral5ForCausalLM"],
        \\  "model_type": "mistral5_nano",
        \\  "torch_dtype": "bfloat16",
        \\  "vocab_size": 64,
        \\  "hidden_size": 128,
        \\  "intermediate_size": 256,
        \\  "num_hidden_layers": 2,
        \\  "num_populated_layers": 2,
        \\  "num_attention_heads": 4,
        \\  "num_key_value_heads": 1,
        \\  "head_dim": 64,
        \\  "max_position_embeddings": 1024,
        \\  "rms_norm_eps": 1e-5,
        \\  "rope_theta": 10000,
        \\  "mistral5_params": {
        \\    "dim": 128,
        \\    "n_layers": 2,
        \\    "head_dim": 64,
        \\    "hidden_dim": 256,
        \\    "n_heads": 4,
        \\    "n_kv_heads": 1,
        \\    "vocab_size": 64,
        \\    "hybrid_layer_pattern": "-*E",
        \\    "squared_relu_tanh_clamp_scale": 16.0,
        \\    "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
        \\    "dsa": {"topk": 16, "n_heads": 2, "head_dim": 32, "norm_eps": 1e-6},
        \\    "moe": {"num_experts": 4, "num_experts_per_tok": 2, "routed_scale": 3.16, "expert_hidden_dim": 64, "expert_latent_dim": 32, "experts_fake_quant": "mxfp4"},
        \\    "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}}
        \\  }
        \\}
    ;
    const params_json =
        \\{
        \\  "vision_encoder": {
        \\    "image_token_id": 10,
        \\    "image_break_token_id": 12,
        \\    "image_end_token_id": 13,
        \\    "hidden_size": 128,
        \\    "intermediate_size": 256,
        \\    "num_hidden_layers": 1,
        \\    "num_attention_heads": 2,
        \\    "mm_projector_id": "patch_merge",
        \\    "spatial_merge_size": 2,
        \\    "image_size": 112,
        \\    "max_image_size": 112,
        \\    "patch_size": 14,
        \\    "rope_theta": 10000.0,
        \\    "add_pre_mm_projector_layer_norm": true,
        \\    "adapter_bias": false,
        \\    "projector_gelu_tanh_approximate": true
        \\  }
        \\}
    ;
    {
        const cfg_p = try std.fmt.allocPrint(allocator, "{s}/config.json", .{dir_path});
        defer allocator.free(cfg_p);
        var cf = try std.Io.Dir.cwd().createFile(io, cfg_p, .{});
        defer cf.close(io);
        try cf.writeStreamingAll(io, cfg_json);

        const par_p = try std.fmt.allocPrint(allocator, "{s}/params.json", .{dir_path});
        defer allocator.free(par_p);
        var pf = try std.Io.Dir.cwd().createFile(io, par_p, .{});
        defer pf.close(io);
        try pf.writeStreamingAll(io, params_json);
    }

    const TSpec = struct {
        name: []const u8,
        dtype: []const u8,
        shape: []const usize,
        bytes: []u8,
    };
    var tlist = std.ArrayList(TSpec).empty;
    defer {
        for (tlist.items) |it| allocator.free(it.bytes);
        tlist.deinit(allocator);
    }

    const addBF16 = struct {
        fn call(alloc: std.mem.Allocator, list: *std.ArrayList(TSpec), name: []const u8, shape: []const usize, seed: u64) !void {
            var n_el: usize = 1;
            for (shape) |d| n_el *= d;
            const buf = try alloc.alloc(u8, n_el * 2);
            const u16p: [*]u16 = @ptrCast(@alignCast(buf.ptr));
            var s = seed ^ 0x517CC1B727220A95;
            for (0..n_el) |i| {
                s = s *% 6364136223846793005 +% 1442695040888963407;
                const val: f32 = (@as(f32, @floatFromInt(@as(u32, @truncate(s >> 40)))) / 16777216.0 - 0.5) * 0.2;
                const b: u32 = @bitCast(val);
                u16p[i] = @truncate(b >> 16);
            }
            try list.append(alloc, .{ .name = name, .dtype = "BF16", .shape = shape, .bytes = buf });
        }
    }.call;

    const addF32 = struct {
        fn call(alloc: std.mem.Allocator, list: *std.ArrayList(TSpec), name: []const u8, shape: []const usize, val: f32) !void {
            var n_el: usize = 1;
            for (shape) |d| n_el *= d;
            const buf = try alloc.alloc(u8, n_el * 4);
            const fp: [*]f32 = @ptrCast(@alignCast(buf.ptr));
            for (0..n_el) |i| fp[i] = val;
            try list.append(alloc, .{ .name = name, .dtype = "F32", .shape = shape, .bytes = buf });
        }
    }.call;

    const addU8 = struct {
        fn call(alloc: std.mem.Allocator, list: *std.ArrayList(TSpec), name: []const u8, shape: []const usize, fill: u8) !void {
            var n_el: usize = 1;
            for (shape) |d| n_el *= d;
            const buf = try alloc.alloc(u8, n_el);
            @memset(buf, fill);
            try list.append(alloc, .{ .name = name, .dtype = "U8", .shape = shape, .bytes = buf });
        }
    }.call;

    const H: usize = 128;
    const V: usize = 64;
    const S: usize = 3;
    // Text backbone
    try addBF16(allocator, &tlist, "tok_embeddings.weight", &.{ V, H }, 1);
    try addF32(allocator, &tlist, "wide_residual_readout.read_logit", &.{S}, 0.1);
    try addBF16(allocator, &tlist, "norm.weight", &.{H}, 2);
    try addBF16(allocator, &tlist, "output.weight", &.{ V, H }, 3);

    // Block 0 ('-'): dense FFN at layers.0 (no attention block)
    try addBF16(allocator, &tlist, "layers.0.ffn_norm.weight", &.{H}, 22);
    try addF32(allocator, &tlist, "layers.0.ffn_connection.reader.read_logit", &.{S}, 0.1);
    try addF32(allocator, &tlist, "layers.0.ffn_connection.writer.discount.retention_logit", &.{S}, 0.1);
    try addF32(allocator, &tlist, "layers.0.ffn_connection.writer.write_logit", &.{S}, 0.1);
    try addBF16(allocator, &tlist, "layers.0.ffn.ffn.w1.weight", &.{ 256, H }, 23);
    try addBF16(allocator, &tlist, "layers.0.ffn.ffn.w2.weight", &.{ H, 256 }, 24);

    // Block 1 ('*E'): DSA + Shortcut MoE at layers.1
    try addBF16(allocator, &tlist, "layers.1.attention_norm.weight", &.{H}, 30);
    try addF32(allocator, &tlist, "layers.1.attention_connection.reader.read_logit", &.{S}, 0.1);
    try addF32(allocator, &tlist, "layers.1.attention_connection.writer.discount.retention_logit", &.{S}, 0.1);
    try addF32(allocator, &tlist, "layers.1.attention_connection.writer.write_logit", &.{S}, 0.1);
    try addBF16(allocator, &tlist, "layers.1.attention.wq.weight", &.{ 256, H }, 31);
    try addBF16(allocator, &tlist, "layers.1.attention.wk.weight", &.{ 64, H }, 32);
    try addBF16(allocator, &tlist, "layers.1.attention.wv.weight", &.{ 64, H }, 33);
    try addBF16(allocator, &tlist, "layers.1.attention.wo.weight", &.{ H, 256 }, 34);
    try addBF16(allocator, &tlist, "layers.1.attention.indexer.wq_b.weight", &.{ 64, H }, 35);
    try addBF16(allocator, &tlist, "layers.1.attention.indexer.wk.weight", &.{ 32, H }, 36);
    try addBF16(allocator, &tlist, "layers.1.attention.indexer.q_input_norm.weight", &.{H}, 37);
    try addBF16(allocator, &tlist, "layers.1.attention.indexer.q_input_norm.bias", &.{H}, 38);
    try addBF16(allocator, &tlist, "layers.1.attention.indexer.k_norm.weight", &.{32}, 39);
    try addBF16(allocator, &tlist, "layers.1.attention.indexer.k_norm.bias", &.{32}, 40);
    try addBF16(allocator, &tlist, "layers.1.attention.indexer.weights_proj.weight", &.{ 2, H }, 41);
    try addBF16(allocator, &tlist, "layers.1.ffn_norm.weight", &.{H}, 42);
    try addF32(allocator, &tlist, "layers.1.ffn_connection.reader.read_logit", &.{S}, 0.1);
    try addF32(allocator, &tlist, "layers.1.ffn_connection.writer.discount.retention_logit", &.{S}, 0.1);
    try addF32(allocator, &tlist, "layers.1.ffn_connection.writer.write_logit", &.{S}, 0.1);
    try addBF16(allocator, &tlist, "layers.1.shortcut_moe_pre_norm.weight", &.{H}, 43);
    try addF32(allocator, &tlist, "layers.1.shortcut_moe_reader.read_logit", &.{S}, 0.1);
    try addBF16(allocator, &tlist, "layers.1.gate.weight", &.{ 4, H }, 44);
    try addF32(allocator, &tlist, "layers.1.router_biases", &.{4}, 0.0);
    try addBF16(allocator, &tlist, "layers.1.shared_experts.w1.weight", &.{ 64, H }, 45);
    try addBF16(allocator, &tlist, "layers.1.shared_experts.w2.weight", &.{ H, 64 }, 46);
    try addBF16(allocator, &tlist, "layers.1.routed_expert_down_proj.weight", &.{ 32, H }, 47);
    try addBF16(allocator, &tlist, "layers.1.routed_expert_norm.weight", &.{32}, 48);
    try addBF16(allocator, &tlist, "layers.1.routed_expert_up_proj.weight", &.{ H, 32 }, 49);
    const exp_names = [_][]const u8{
        "layers.1.experts.0.w1.weight",       "layers.1.experts.1.w1.weight",
        "layers.1.experts.2.w1.weight",       "layers.1.experts.3.w1.weight",
        "layers.1.experts.0.w1.weight_scale", "layers.1.experts.1.w1.weight_scale",
        "layers.1.experts.2.w1.weight_scale", "layers.1.experts.3.w1.weight_scale",
        "layers.1.experts.0.w2.weight",       "layers.1.experts.1.w2.weight",
        "layers.1.experts.2.w2.weight",       "layers.1.experts.3.w2.weight",
        "layers.1.experts.0.w2.weight_scale", "layers.1.experts.1.w2.weight_scale",
        "layers.1.experts.2.w2.weight_scale", "layers.1.experts.3.w2.weight_scale",
    };
    for (exp_names[0..4]) |en| try addU8(allocator, &tlist, en, &.{ 64, 16 }, 0x11);
    for (exp_names[4..8]) |en| try addU8(allocator, &tlist, en, &.{ 64, 1 }, 0x7f);
    for (exp_names[8..12]) |en| try addU8(allocator, &tlist, en, &.{ 32, 32 }, 0x11);
    for (exp_names[12..16]) |en| try addU8(allocator, &tlist, en, &.{ 32, 2 }, 0x7f);

    // Vision weights (128 hidden, 256 inter, 1 layer, 2 heads, head_dim=64, patch_size=14, merge=2)
    try addBF16(allocator, &tlist, "vision_encoder.patch_conv.weight", &.{ 128, 3, 14, 14 }, 70);
    try addBF16(allocator, &tlist, "vision_encoder.ln_pre.weight", &.{128}, 71);
    try addBF16(allocator, &tlist, "vision_encoder.transformer.layers.0.attention_norm.weight", &.{128}, 72);
    try addBF16(allocator, &tlist, "vision_encoder.transformer.layers.0.attention.wq.weight", &.{ 128, 128 }, 73);
    try addBF16(allocator, &tlist, "vision_encoder.transformer.layers.0.attention.wk.weight", &.{ 128, 128 }, 74);
    try addBF16(allocator, &tlist, "vision_encoder.transformer.layers.0.attention.wv.weight", &.{ 128, 128 }, 75);
    try addBF16(allocator, &tlist, "vision_encoder.transformer.layers.0.attention.wo.weight", &.{ 128, 128 }, 76);
    try addBF16(allocator, &tlist, "vision_encoder.transformer.layers.0.ffn_norm.weight", &.{128}, 77);
    try addBF16(allocator, &tlist, "vision_encoder.transformer.layers.0.feed_forward.w1.weight", &.{ 256, 128 }, 78);
    try addBF16(allocator, &tlist, "vision_encoder.transformer.layers.0.feed_forward.w3.weight", &.{ 256, 128 }, 79);
    try addBF16(allocator, &tlist, "vision_encoder.transformer.layers.0.feed_forward.w2.weight", &.{ 128, 256 }, 80);
    try addBF16(allocator, &tlist, "pre_mm_projector_norm.weight", &.{128}, 81);
    try addBF16(allocator, &tlist, "patch_merger.merging_layer.weight", &.{ 128, 512 }, 82);
    try addBF16(allocator, &tlist, "vision_language_adapter.w_in.weight", &.{ 128, 128 }, 83);
    try addBF16(allocator, &tlist, "vision_language_adapter.w_out.weight", &.{ 128, 128 }, 84);

    // Build safetensors file
    var hdr_obj = std.ArrayList(u8).empty;
    defer hdr_obj.deinit(allocator);
    try hdr_obj.append(allocator, '{');
    var data_off: usize = 0;
    for (tlist.items, 0..) |it, idx| {
        if (idx > 0) try hdr_obj.append(allocator, ',');
        try hdr_obj.append(allocator, '"');
        try hdr_obj.appendSlice(allocator, it.name);
        try hdr_obj.appendSlice(allocator, "\":{\"dtype\":\"");
        try hdr_obj.appendSlice(allocator, it.dtype);
        try hdr_obj.appendSlice(allocator, "\",\"shape\":[");
        for (it.shape, 0..) |s_dim, si| {
            if (si > 0) try hdr_obj.append(allocator, ',');
            const ds = try std.fmt.allocPrint(allocator, "{d}", .{s_dim});
            defer allocator.free(ds);
            try hdr_obj.appendSlice(allocator, ds);
        }
        const off_str = try std.fmt.allocPrint(allocator, "],\"data_offsets\":[{d},{d}]}}", .{ data_off, data_off + it.bytes.len });
        defer allocator.free(off_str);
        try hdr_obj.appendSlice(allocator, off_str);
        data_off += it.bytes.len;
    }
    try hdr_obj.append(allocator, '}');

    const st_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{dir_path});
    defer allocator.free(st_path);
    {
        var sf = try std.Io.Dir.cwd().createFile(io, st_path, .{});
        defer sf.close(io);
        var hdr_len_le: [8]u8 = undefined;
        std.mem.writeInt(u64, &hdr_len_le, hdr_obj.items.len, .little);
        try sf.writeStreamingAll(io, &hdr_len_le);
        try sf.writeStreamingAll(io, hdr_obj.items);
        for (tlist.items) |it| try sf.writeStreamingAll(io, it.bytes);
    }

    var discard_buf: [256]u8 = undefined;
    var disc = std.Io.Writer.Discarding.init(&discard_buf);
    _ = try m5_pack.packMistral5CheckpointAtomic(allocator, dir_path, pack_path, &disc.writer);

    const pinfo = try m5_weights.readPackVramInfo(allocator, pack_path, 1);
    if (!pinfo.has_vision) return error.VerificationFailed;

    const ecfg = m5_engine.EngineConfig{
        .max_seq_len = 256,
        .max_chunk = 64,
        .max_active_seqs = 2,
        .use_mtp = false,
        .enforce_zero_eager_decode = true,
    };
    const br = m5_engine.estimateVramBreakdown(&pinfo, ecfg, 1);
    if (br.vision_scratch_bytes == 0 or br.total_bytes <= br.weights_bytes) return error.VerificationFailed;

    var eng = try m5_engine.Mistral5Engine.initFromPack(allocator, io, device, topo, gpu_list[0..1], hsaco_dir, mem_kind, pack_path, ecfg);
    defer eng.deinit();

    const mi = eng.modelInfo();
    if (!mi.supports_vision or mi.expand_image_tokens == null) return error.VerificationFailed;

    var prompt_ids = std.ArrayList(u32).empty;
    defer prompt_ids.deinit(allocator);
    try prompt_ids.append(allocator, 1);
    try mi.expand_image_tokens.?(mi.expand_image_ctx, allocator, &prompt_ids, 28, 28);
    try prompt_ids.append(allocator, 3);

    const rgb = try allocator.alloc(u8, 28 * 28 * 3);
    for (rgb, 0..) |*px, idx| px.* = @intCast((idx * 17 + 5) & 255);
    var imgs = [_]mm.DecodedImage{.{ .allocator = allocator, .width = 28, .height = 28, .rgb = rgb }};
    var imgs_owned_by_eng = false;
    defer if (!imgs_owned_by_eng) {
        for (&imgs) |*im| im.deinit();
    };

    const rid = try eng.enqueue(prompt_ids.items, &imgs, .{ .max_tokens = 2, .temperature = 0.0 }, 2);
    imgs_owned_by_eng = true;
    var finished = false;
    var guard: usize = 0;
    while (!finished and guard < 32) : (guard += 1) {
        _ = try eng.step();
        const ds = try eng.takeDeltas(allocator);
        defer allocator.free(ds);
        for (ds) |d| {
            if (d.req_id == rid and d.finished) finished = true;
        }
    }
    if (!finished) return error.VerificationFailed;

    try out.print("[PASS] mistral5_engine_multimodal_e2e: has_vision=true expanded_prompt_len={d}\n", .{prompt_ids.items.len});
}

pub fn runTestMistral5Vision(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    gpu_list: []const u32,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const dev_idx: u32 = 0;
    try testSyntheticVitParity(allocator, io, device, dev_idx, mem_kind, q, sig, hsaco_dir, out);
    try testVcnDmaBufParity(allocator, io, device, dev_idx, mem_kind, q, sig, hsaco_dir, topo, out);
    try testSyntheticEngineMultimodal(allocator, io, device, hsaco_dir, topo, gpu_list, mem_kind, out);
}

test "mistral5PixtralGridAndTokenExpansion matches mistral_common" {
    const allocator = std.testing.allocator;
    const cfg = m5_vision.Mistral5VisionConfig{};

    // Square exact multiple (560x560 -> 20x20 tokens -> 40x40 patches)
    const g1 = try m5_vision.computeImageGrid(cfg, 560, 560);
    try std.testing.expectEqual(@as(u32, 20), g1.tok_w);
    try std.testing.expectEqual(@as(u32, 20), g1.tok_h);
    try std.testing.expectEqual(@as(u32, 40), g1.grid_w);
    try std.testing.expectEqual(@as(u32, 40), g1.grid_h);
    try std.testing.expectEqual(@as(u32, 400), g1.n_merged);
    try std.testing.expectEqual(@as(u32, 20 * 21), g1.n_expanded_tokens);

    // Oversized rectangular (2000x1000 -> scaled to 1540x770 -> w_tok=55, h_tok=28)
    const g2 = try m5_vision.computeImageGrid(cfg, 2000, 1000);
    try std.testing.expectEqual(@as(u32, 55), g2.tok_w);
    try std.testing.expectEqual(@as(u32, 28), g2.tok_h);

    // Token expansion on 2x2 merged grid (56x56): [10, 10, 12, 10, 10, 13]
    const g3 = try m5_vision.computeImageGrid(cfg, 56, 56);
    var ids = std.ArrayList(u32).empty;
    defer ids.deinit(allocator);
    try m5_vision.appendExpandedImageTokens(allocator, &ids, cfg, g3);
    try std.testing.expectEqualSlices(u32, &.{ 10, 10, 12, 10, 10, 13 }, ids.items);
}
