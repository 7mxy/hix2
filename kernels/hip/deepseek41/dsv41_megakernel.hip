// HIX2-KIR: DeepSeek-V4.1 Persistent RUN_ONCE Megakernel (RDNA1/RDNA2/RDNA3 Wave32)
// Entrypoints:
//   - hix2_dsv41_decode_megakernel_v6
//   - hix2_dsv41_decode_megakernel_v6_tp
//   - hix2_dsv41_decode_slice_v6_tp
//   - hix2_dsv41_verify_megakernel_v6_tp_m6
//   - hix2_dsv41_verify_megakernel_v6_tp_m8
//
// Targets:
//   gfx1030: vgpr <= 128, sgpr <= 96, 0v/0s spills, 0B scratch, 0 flat_*
//   gfx1100: vgpr <= 144, sgpr <= 96, 0v/0s spills, 0B scratch, 0 flat_*
//   gfx1011: vgpr <= 128, sgpr <= 96, 0v/0s spills, 0B scratch, 0 flat_*

#include "hix2_dsv41_mega_phases.h"

#if defined(HIX2_RDNA3)
#define HIX2_DS41_MEGA_KERNEL(NAME, ARGS_T, ARG) \
    extern "C" __global__ __launch_bounds__(256) \
    __attribute__((amdgpu_waves_per_eu(10, 16))) \
    void NAME(ARGS_T ARG)
#else
#define HIX2_DS41_MEGA_KERNEL(NAME, ARGS_T, ARG) \
    extern "C" __global__ __launch_bounds__(256) \
    __attribute__((amdgpu_waves_per_eu(8, 16))) \
    void NAME(ARGS_T ARG)
#endif

namespace {

template <uint32_t MaxM>
__shared__ ds41_mega::MegaSmem<MaxM> g_ds41_smem;

__shared__ ds41_mega::MegaLoopState g_ds41_loop;

template <bool IsVerify, uint32_t MaxM, bool IsTp, bool EnableProfile, int SliceKind>
__device__ __forceinline__ void dsv41_megakernel_body(
    uint64_t state_va_arg,
    uint32_t dyn_layer_begin = 0u,
    uint32_t dyn_layer_end = 0u,
    uint32_t dyn_slice_kind = SliceKind,
    uint32_t dyn_slice_flags = 0u) {
    using namespace ds41_mega;
    auto& smem = g_ds41_smem<MaxM>;
    auto& lp = g_ds41_loop;

    const uint32_t tid0 = static_cast<uint32_t>(threadIdx.x);
    if (tid0 == 0u) {
        G_CPTR(Hix2Ds41MegaState) st0 = reinterpret_cast<G_CPTR(Hix2Ds41MegaState)>(hix2_uniform_u64<true>(state_va_arg));
        G_CPTR(Hix2Ds41StepPacket) pkt = reinterpret_cast<G_CPTR(Hix2Ds41StepPacket)>(st0->step_pkt_va);
        const uint32_t mc = st0->mega_ctas;
        const uint32_t cmd = __hip_atomic_load(
            const_cast<G_PTR(uint32_t)>(&pkt->cmd), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        const uint64_t seq = __hip_atomic_load(
            const_cast<G_PTR(uint64_t)>(&pkt->seq), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        const uint32_t raw_m = IsVerify ? pkt->m_tokens : 1u;
        const uint32_t m_clamped = (raw_m == 0u) ? 1u : ((raw_m > MaxM) ? MaxM : raw_m);
        const uint32_t pkt_flags = pkt->flags;
        const uint32_t nl = st0->num_layers;
        const uint32_t e0 = st0->engram_layer0;
        const uint32_t e1 = st0->engram_layer1;

        uint32_t l_begin = 0u;
        uint32_t l_end = nl;
        uint32_t run_embed = 1u;
        uint32_t run_lm = 1u;
        uint32_t has_prev = 0u;
        const uint32_t eff_kind = (SliceKind == kSliceDynamic) ? dyn_slice_kind : static_cast<uint32_t>(SliceKind);
        if (eff_kind == kSliceSeg0) {
            l_end = (e0 < nl) ? e0 : nl;
            run_lm = 0u;
        } else if (eff_kind == kSliceSeg1) {
            l_begin = (e0 < nl) ? e0 : nl;
            l_end = (e1 < nl) ? e1 : nl;
            run_embed = 0u;
            run_lm = 0u;
            has_prev = (l_begin > 0u) ? 1u : 0u;
        } else if (eff_kind == kSliceSeg2) {
            l_begin = (e1 < nl) ? e1 : nl;
            run_embed = 0u;
            has_prev = (l_begin > 0u) ? 1u : 0u;
        } else if (eff_kind == kSliceDynamic) {
            l_begin = (dyn_layer_begin < nl) ? dyn_layer_begin : nl;
            l_end = (dyn_layer_end <= nl && dyn_layer_end >= l_begin) ? dyn_layer_end : nl;
            run_embed = ((dyn_slice_flags & HIX2_DS41_SLICE_FLAG_RUN_EMBED) != 0u) ? 1u : 0u;
            run_lm = ((dyn_slice_flags & HIX2_DS41_SLICE_FLAG_RUN_LM) != 0u) ? 1u : 0u;
            has_prev = ((dyn_slice_flags & HIX2_DS41_SLICE_FLAG_HAS_PREV) != 0u) ? 1u : 0u;
        }

        G_CPTR(uint32_t) bgen = reinterpret_cast<G_CPTR(uint32_t)>(st0->barrier_gen_va);
        uint32_t init_gen = hix2_load_u32_glc(bgen) & kHix2MegaGenMask;
        if (hix2_load_u32_glc(bgen + HIX2_MEGA_ABORT_WORD_OFF) != 0u) {
            init_gen |= kHix2MegaAbortBit;
        }
        lp.state_va = state_va_arg;
        lp.seen_seq = seq;
        lp.t0_clk = gpu_wall_clock64();
        lp.p2p_timeout_ticks = resolve_timeout_ticks(st0);
        lp.step_gen = init_gen;
        lp.cta = static_cast<uint32_t>(blockIdx.x);
        lp.mega_ctas = (mc != 0u) ? mc : static_cast<uint32_t>(gridDim.x);
        lp.v6_site = kSiteQkv;
        lp.v6_next_phase = kPhQrKvPrep;
        lp.layer_idx = l_begin;
        lp.layer_end = l_end;
        lp.cmd = cmd;
        lp.pos_start = pkt->pos_start;
        lp.m_tokens = m_clamped;
        lp.pkt_flags = pkt_flags;
        lp.slice_kind = eff_kind;
        lp.slice_flags = dyn_slice_flags;
        lp.has_prev = has_prev;
        lp.engram_buf_idx = ((pkt_flags & HIX2_DS41_PKT_FLAG_ENGRAM_BUF1) != 0u) ? 1u : 0u;
        lp.run_lm = run_lm;
        lp.need_full_logits = ((pkt_flags & HIX2_DS41_PKT_FLAG_FULL_LOGITS) != 0u) ? 1u : 0u;
        lp.lm_n_out = (IsVerify || ((pkt_flags & HIX2_DS41_PKT_FLAG_FULL_LOGITS) != 0u)) ? m_clamped : 1u;
        lp.p2p_seq_ar1 = 0u;
        lp.p2p_seq_ar2 = 0u;
        lp.p2p_ar1_active = 0u;
        lp.p2p_ar2_active = 0u;
        lp.ar_is_ar2 = 0u;
        lp.comp_new_rows = 0u;
        for (uint32_t t = 0u; t < MaxM; ++t) lp.tokens[t] = pkt->tokens[t];

        if (cmd == HIX2_DS41_MEGA_CMD_SHUTDOWN || cmd == HIX2_DS41_MEGA_CMD_NONE) {
            lp.phase = kPhDone;
        } else {
            if constexpr (EnableProfile) {
                if (st0->profile_va != 0ull && blockIdx.x == 0u) {
                    reinterpret_cast<G_PTR(uint64_t)>(st0->profile_va)[31] = lp.t0_clk;
                }
            }
            if (run_embed != 0u) {
                lp.phase = kPhEmbed;
            } else if (l_begin < l_end) {
                lp.phase = kPhEngram;
            } else if (run_lm != 0u) {
                lp.phase = kPhFinalCollapse;
            } else {
                lp.phase = kPhDone;
            }
        }
    }
    __syncthreads();

    auto grid_sync = [&](bool inv_vec, bool inv_smem) __attribute__((always_inline)) {
        (void)inv_smem;
        G_CPTR(Hix2Ds41MegaState) st_s = reinterpret_cast<G_CPTR(Hix2Ds41MegaState)>(hix2_uniform_u64<true>(lp.state_va));
        // Always invalidate K$ (s_dcache) alongside GL0/GL1 so uniform scalar reads of
        // per-layer overwritten buffers (x_sc_va, mhc_part_va, gates_va, mla_part_lse_va,
        // router_ids_va, router_wts_va) never observe stale values across phases/layers.
        if (inv_vec) {
            hix2_mega_barrier_sync<true, true, false, true>(
                reinterpret_cast<G_PTR(uint32_t)>(st_s->barrier_ctr_va),
                reinterpret_cast<G_PTR(uint32_t)>(st_s->barrier_gen_va),
                hix2_uniform_u32<true>(lp.mega_ctas),
                &lp.step_gen);
        } else {
            hix2_mega_barrier_sync<false, false, false, true>(
                reinterpret_cast<G_PTR(uint32_t)>(st_s->barrier_ctr_va),
                reinterpret_cast<G_PTR(uint32_t)>(st_s->barrier_gen_va),
                hix2_uniform_u32<true>(lp.mega_ctas),
                &lp.step_gen);
        }
    };

    auto schedule_v6 = [&](uint32_t site, uint32_t next_ph) __attribute__((always_inline)) {
        lp.v6_site = site;
        asm volatile("" ::: "memory");
        lp.v6_next_phase = next_ph;
        asm volatile("" ::: "memory");
        lp.phase = kPhV6Dispatch;
    };

    // Reducible state machine with SINGLE kPhV6Dispatch call site for all HI2 v6 projections.
    while (true) {
        const uint32_t ph = hix2_uniform_u32<false>(lp.phase);
        if (ph == kPhDone || __builtin_expect(hix2_mega_sync_aborted(lp.step_gen), 0)) break;

        const uint64_t state_va = hix2_uniform_u64<false>(lp.state_va);
        G_CPTR(Hix2Ds41MegaState) st = reinterpret_cast<G_CPTR(Hix2Ds41MegaState)>(state_va);
        const uint32_t cta = hix2_uniform_u32<false>(lp.cta);
        const uint32_t mega_ctas = hix2_uniform_u32<false>(lp.mega_ctas);
        const uint32_t tid = hix2_phase_u32(static_cast<uint32_t>(threadIdx.x));
        const uint32_t wave = hix2_uniform_u32<false>(tid >> 5);
        const uint32_t lane = tid & 31u;
        const uint32_t m_tokens = hix2_uniform_u32<false>(lp.m_tokens);
        const uint32_t pos_start = hix2_uniform_u32<false>(lp.pos_start);

        switch (ph) {
            case kPhEmbed: {
                phase_embed_gather(st, lp, cta, mega_ctas, tid);
                if constexpr (EnableProfile) prof_mark(st->profile_va, 0u, cta, tid);
                grid_sync(true, false);
                if (tid == 0u) lp.phase = (lp.layer_idx < lp.layer_end) ? kPhEngram : (lp.run_lm ? kPhFinalCollapse : kPhDone);
                break;
            }
            case kPhEngram: {
                G_CPTR(Hix2Ds41MegaLayerDesc) lay = layer_ptr(st, hix2_uniform_u32<true>(lp.layer_idx));
                if ((lay->flags & HIX2_DS41_LAY_HAS_ENGRAM) != 0u) {
                    const bool no_eng = ((st->state_flags & HIX2_DS41_ST_ALLOW_NO_ENGRAM) != 0u) ||
                                        ((lp.pkt_flags & HIX2_DS41_PKT_FLAG_ALLOW_NO_ENGRAM) != 0u);
                    if (!no_eng) {
                        phase_engram_wait_cta0(st, lay, lp, cta, tid, &lp.step_gen, lp.p2p_timeout_ticks);
                        grid_sync(true, true);
                        if (!hix2_mega_sync_aborted(lp.step_gen)) {
                            phase_engram_dequant_f8(st, lay, lp, cta, mega_ctas, tid);
                            grid_sync(true, false);
                            phase_engram_wkv_mxfp8(st, lay, lp, cta, mega_ctas, wave, lane);
                            grid_sync(true, false);
                            phase_engram_gate_add(st, lay, lp, cta, mega_ctas, tid, wave, lane, smem.red);
                            grid_sync(true, false);
                        }
                    }
                }
                if constexpr (EnableProfile) prof_mark(st->profile_va, 1u, cta, tid);
                if (tid == 0u) lp.phase = kPhAttnMhcPart;
                break;
            }
            case kPhAttnMhcPart: {
                G_CPTR(Hix2Ds41MegaLayerDesc) lay = layer_ptr(st, hix2_uniform_u32<true>(lp.layer_idx));
                phase_dspark_tap_capture(st, lay, m_tokens, cta, mega_ctas, tid);
                phase_mhc_proj_part<MaxM>(st, lay->hc_attn_fn_va, m_tokens, cta, mega_ctas, tid, wave, lane, smem.mhc.red);
                grid_sync(true, false);
                if (tid == 0u) lp.phase = kPhAttnMhcNorm;
                break;
            }
            case kPhAttnMhcNorm: {
                G_CPTR(Hix2Ds41MegaLayerDesc) lay = layer_ptr(st, hix2_uniform_u32<true>(lp.layer_idx));
                for (uint32_t m = cta; m < m_tokens; m += mega_ctas) {
                    mhc_sinkhorn20_redundant(st, lay->hc_attn_base_va, lay->hc_attn_scale_va, st->gates_va, m, tid, smem.mhc.proj);
                    float pm[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                    if (lp.has_prev != 0u) {
                        G_CPTR(float) prev_g = reinterpret_cast<G_CPTR(float)>(st->prev_gates_va) + static_cast<uint64_t>(m) * 24u;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) pm[i] = prev_g[i];
                    }
                    phase_rmsnorm_fwht_i8_row(
                        st->res_va, lay->attn_norm_va, (lay->flags & HIX2_DS41_LAY_ATTN_NORM_BF16) != 0u,
                        true, lp.has_prev != 0u, pm,
                        st->norm_out_va, st->x_i8_va, st->x_sc_va,
                        st->hidden_size, st->hc_count, m, 0u, st->hi2_rot_in, st->hi2_col_seed,
                        st->rms_eps, tid, wave, lane, smem.mhc.red);
                }
                if constexpr (EnableProfile) prof_mark(st->profile_va, 2u, cta, tid);
                grid_sync(true, false);
                if (tid == 0u) schedule_v6(kSiteQkv, kPhQrKvPrep);
                break;
            }
            case kPhV6Dispatch: {
                // Accumulate via mod-2^64 (-= t0 before, += t1 after) so no live
                // 64-bit timestamp spans phase_v6_dispatch_site or grid_sync.
                if constexpr (EnableProfile) {
                    if (st->profile_va != 0ull && cta == 0u && tid == 0u) {
                        const uint32_t s0 = hix2_uniform_u32<false>(lp.v6_site);
                        if (s0 <= kSiteLmHead) {
                            reinterpret_cast<G_PTR(uint64_t)>(st->profile_va)[9u + s0] -= gpu_wall_clock64();
                        }
                    }
                }
                phase_v6_dispatch_site<IsTp, MaxM>(lp, smem);
                const bool fused_ar1_push = IsTp &&
                    hix2_uniform_u32<false>(lp.v6_site) == kSiteWoB &&
                    hix2_uniform_u32<false>(lp.p2p_ar1_active) == 3u;
                if (!fused_ar1_push) {
                    grid_sync(true, false);
                }
                G_CPTR(Hix2Ds41MegaState) st_p = reinterpret_cast<G_CPTR(Hix2Ds41MegaState)>(hix2_uniform_u64<false>(lp.state_va));
                const uint32_t site_p = hix2_uniform_u32<false>(lp.v6_site);
                if constexpr (EnableProfile) {
                    if (st_p->profile_va != 0ull && hix2_uniform_u32<false>(lp.cta) == 0u && static_cast<uint32_t>(threadIdx.x) == 0u && site_p <= kSiteLmHead) {
                        reinterpret_cast<G_PTR(uint64_t)>(st_p->profile_va)[9u + site_p] += gpu_wall_clock64();
                    }
                }
                if (static_cast<uint32_t>(threadIdx.x) == 0u) {
                    if (fused_ar1_push) {
                        // Fused 1-hop flat WoB push (m=1..8): jump straight to sync (skip phase_ar1_nt_push).
                        lp.phase = kPhAr1Push;
                    } else if (site_p == kSiteWqB) {
                        G_CPTR(Hix2Ds41MegaLayerDesc) lay_p = layer_ptr(st_p, hix2_uniform_u32<false>(lp.layer_idx));
                        if ((lay_p->flags & HIX2_DS41_LAY_IS_KV_SOURCE) != 0u) {
                            schedule_v6(kSiteCompPool, kPhCompPoolReduce);
                        } else if ((lay_p->flags & HIX2_DS41_LAY_IS_INDEX_SOURCE) != 0u) {
                            schedule_v6(kSiteIdxWqB, kPhIdxScore);
                        } else {
                            lp.phase = kPhMlaSplitK;
                        }
                    } else if (site_p == kSiteSharedW13) {
                        // kSiteMoeW13 now fuses shared_w13 + routed moe_w13; keep fallback redirect if ever scheduled.
                        lp.phase = kPhMoeQuant;
                    } else {
                        lp.phase = lp.v6_next_phase;
                    }
                }
                break;
            }
            case kPhQrKvPrep: {
                G_CPTR(Hix2Ds41MegaLayerDesc) lay = layer_ptr(st, hix2_uniform_u32<true>(lp.layer_idx));
                const bool compressed = (lay->compress_ratio != 0u);
                const float theta = compressed ? st->compress_rope_theta : st->rope_theta;
                const uint32_t orig_max = compressed ? st->rope_compress_orig_max_pos : 0u;
                for (uint32_t m = cta; m < m_tokens; m += mega_ctas) {
                    phase_rmsnorm_fwht_i8_row(
                        st->qr_va, lay->q_norm_va, (lay->flags & HIX2_DS41_LAY_Q_NORM_BF16) != 0u,
                        false, false, nullptr,
                        st->qr_va, st->x_i8_alt_va, st->x_sc_alt_va,
                        st->q_lora_rank, 1u, m, 0u, st->hi2_rot_in, st->hi2_col_seed,
                        st->rms_eps, tid, wave, lane, smem.red);
                    phase_rmsnorm_fwht_i8_row(
                        st->kv_va, lay->kv_norm_va, (lay->flags & HIX2_DS41_LAY_KV_NORM_BF16) != 0u,
                        false, false, nullptr,
                        st->kv_va, 0ull, 0ull,
                        st->head_dim, 1u, m, 0u, st->hi2_rot_in, st->hi2_col_seed,
                        st->rms_eps, tid, wave, lane, smem.red);
                }
                grid_sync(true, false);
                phase_rope_partial_row(
                    st->kv_va, m_tokens, 1u, st->head_dim, st->qk_rope_head_dim, pos_start, 1u, false, compressed, orig_max,
                    theta, st->rope_compress_factor, st->rope_compress_beta_fast, st->rope_compress_beta_slow,
                    cta * kWaves + wave, mega_ctas * kWaves, lane);
                grid_sync(true, false);
                if constexpr (EnableProfile) prof_mark(st->profile_va, 3u, cta, tid);
                if (tid == 0u) schedule_v6(kSiteWqB, kPhMlaSplitK);
                break;
            }
            case kPhCompPoolReduce: {
                G_CPTR(Hix2Ds41MegaLayerDesc) lay = layer_ptr(st, hix2_uniform_u32<true>(lp.layer_idx));
                const uint32_t ratio = lay->compress_ratio;
                const uint32_t owner = lay->kv_source_slot;
                const uint32_t hd = st->head_dim;
                uint32_t new_rows = 0u;
                if (ratio == 1u) {
                    new_rows = m_tokens;
                } else {
                    uint32_t tok_off = 0u;
                    if ((pos_start & 1u) != 0u) { new_rows = 1u; tok_off = 1u; }
                    new_rows += (m_tokens - tok_off) >> 1;
                }
                if (cta == 0u) {
                    const uint32_t row_start = pos_start / ratio;
                    const bool main_kv_i8 = ((st->state_flags & HIX2_DS41_ST_MAIN_KV_I8) != 0u);
                    G_PTR(uint16_t) main_kv = main_kv_i8
                        ? reinterpret_cast<G_PTR(uint16_t)>(st->comp_kv_tmp_va)
                        : (reinterpret_cast<G_PTR(uint16_t)>(st->main_kv_vas[owner]) + static_cast<uint64_t>(row_start) * hd);
                    G_CPTR(uint16_t) kv_tmp = reinterpret_cast<G_CPTR(uint16_t)>(st->comp_kv_tmp_va);
                    G_CPTR(uint16_t) gt_tmp = reinterpret_cast<G_CPTR(uint16_t)>(st->comp_gate_tmp_va);
                    if (ratio == 1u) {
                        if (!main_kv_i8) {
                            const uint32_t n = m_tokens * hd;
                            for (uint32_t i = tid; i < n; i += kThreads) main_kv[i] = kv_tmp[i];
                        }
                    } else {
                        G_PTR(uint16_t) pkv = reinterpret_cast<G_PTR(uint16_t)>(st->partial_kv_vas[owner]);
                        G_PTR(uint16_t) pgt = reinterpret_cast<G_PTR(uint16_t)>(st->partial_gate_vas[owner]);
                        uint32_t nr = 0u, tok_off = 0u;
                        if ((pos_start & 1u) != 0u) {
                            for (uint32_t d = tid; d < hd; d += kThreads) {
                                const float g0 = hix2_h_bits2f(pgt[d]), g1 = hix2_h_bits2f(gt_tmp[d]);
                                const float hi = fmaxf(g0, g1), p0 = exp_f32(g0 - hi), p1 = exp_f32(g1 - hi);
                                main_kv[d] =
                                    hix2_f2h_bits((hix2_h_bits2f(pkv[d]) * p0 + hix2_h_bits2f(kv_tmp[d]) * p1) / (p0 + p1));
                            }
                            nr = 1u; tok_off = 1u;
                        }
                        const uint32_t rem = m_tokens - tok_off;
                        for (uint32_t pr = 0u; pr < (rem >> 1); ++pr) {
                            const uint32_t t0 = tok_off + pr * 2u;
                            for (uint32_t d = tid; d < hd; d += kThreads) {
                                const float g0 = hix2_h_bits2f(gt_tmp[static_cast<uint64_t>(t0) * hd + d]);
                                const float g1 = hix2_h_bits2f(gt_tmp[static_cast<uint64_t>(t0 + 1u) * hd + d]);
                                const float hi = fmaxf(g0, g1), p0 = exp_f32(g0 - hi), p1 = exp_f32(g1 - hi);
                                main_kv[static_cast<uint64_t>(nr + pr) * hd + d] =
                                    hix2_f2h_bits((hix2_h_bits2f(kv_tmp[static_cast<uint64_t>(t0) * hd + d]) * p0 +
                                                   hix2_h_bits2f(kv_tmp[static_cast<uint64_t>(t0 + 1u) * hd + d]) * p1) / (p0 + p1));
                            }
                        }
                        if ((rem & 1u) != 0u) {
                            const uint32_t last = m_tokens - 1u;
                            for (uint32_t d = tid; d < hd; d += kThreads) {
                                pkv[d] = kv_tmp[static_cast<uint64_t>(last) * hd + d];
                                pgt[d] = gt_tmp[static_cast<uint64_t>(last) * hd + d];
                            }
                        }
                    }
                }
                grid_sync(true, false);
                if (tid == 0u) {
                    lp.comp_new_rows = new_rows;
                    lp.phase = (new_rows > 0u)
                        ? kPhCompNormPrep
                        : (((lay->flags & HIX2_DS41_LAY_IS_INDEX_SOURCE) != 0u) ? kPhV6Dispatch : kPhMlaSplitK);
                    if (new_rows == 0u && (lay->flags & HIX2_DS41_LAY_IS_INDEX_SOURCE) != 0u) {
                        schedule_v6(kSiteIdxWqB, kPhIdxScore);
                    }
                }
                break;
            }
            case kPhCompNormPrep: {
                G_CPTR(Hix2Ds41MegaLayerDesc) lay = layer_ptr(st, hix2_uniform_u32<true>(lp.layer_idx));
                const uint32_t row_start = pos_start / lay->compress_ratio;
                const bool main_kv_i8 = ((st->state_flags & HIX2_DS41_ST_MAIN_KV_I8) != 0u);
                const uint64_t main_dst = main_kv_i8
                    ? st->comp_kv_tmp_va
                    : (st->main_kv_vas[lay->kv_source_slot] + static_cast<uint64_t>(row_start) * st->head_dim * 2ull);
                const uint32_t new_rows = hix2_uniform_u32<true>(lp.comp_new_rows);
                for (uint32_t nr = cta; nr < new_rows; nr += mega_ctas) {
                    phase_rmsnorm_fwht_i8_row(
                        main_dst, lay->comp_norm_va, (lay->flags & HIX2_DS41_LAY_COMP_NORM_BF16) != 0u,
                        false, false, nullptr,
                        main_dst, st->x_i8_va, st->x_sc_va,
                        st->head_dim, 1u, nr, 0u, st->hi2_rot_in, st->hi2_col_seed,
                        st->rms_eps, tid, wave, lane, smem.red);
                }
                grid_sync(true, false);
                if (tid == 0u) {
                    if (lay->idx_wk_desc_va != 0ull) schedule_v6(kSiteIdxWk, kPhCompIdxNormRope);
                    else lp.phase = kPhCompIdxNormRope;
                }
                break;
            }
            case kPhCompIdxNormRope: {
                G_CPTR(Hix2Ds41MegaLayerDesc) lay = layer_ptr(st, hix2_uniform_u32<true>(lp.layer_idx));
                const uint32_t ratio = lay->compress_ratio;
                const uint32_t row_start = pos_start / ratio;
                const uint32_t new_rows = hix2_uniform_u32<true>(lp.comp_new_rows);
                const bool main_kv_i8 = ((st->state_flags & HIX2_DS41_ST_MAIN_KV_I8) != 0u);
                const uint64_t main_dst = main_kv_i8
                    ? st->comp_kv_tmp_va
                    : (st->main_kv_vas[lay->kv_source_slot] + static_cast<uint64_t>(row_start) * st->head_dim * 2ull);
                if (lay->idx_wk_desc_va != 0ull) {
                    const uint64_t idx_dst = st->index_k_vas[lay->kv_source_slot] + static_cast<uint64_t>(row_start) * st->indexer_head_dim * 2ull;
                    for (uint32_t nr = cta; nr < new_rows; nr += mega_ctas) {
                        phase_rmsnorm_fwht_i8_row(
                            idx_dst, lay->idx_k_norm_va, (lay->flags & HIX2_DS41_LAY_IDX_K_NORM_BF16) != 0u,
                            false, false, nullptr,
                            idx_dst, 0ull, 0ull,
                            st->indexer_head_dim, 1u, nr, 0u, st->hi2_rot_in, st->hi2_col_seed,
                            st->rms_eps, tid, wave, lane, smem.red);
                    }
                    grid_sync(true, false);
                    phase_rope_partial_row(
                        idx_dst, new_rows, 1u, st->indexer_head_dim, st->qk_rope_head_dim,
                        row_start * ratio, ratio, false, true, st->rope_compress_orig_max_pos,
                        st->compress_rope_theta, st->rope_compress_factor, st->rope_compress_beta_fast, st->rope_compress_beta_slow,
                        cta * kWaves + wave, mega_ctas * kWaves, lane);
                }
                phase_rope_partial_row(
                    main_dst, new_rows, 1u, st->head_dim, st->qk_rope_head_dim,
                    row_start * ratio, ratio, false, true, st->rope_compress_orig_max_pos,
                    st->compress_rope_theta, st->rope_compress_factor, st->rope_compress_beta_fast, st->rope_compress_beta_slow,
                    cta * kWaves + wave, mega_ctas * kWaves, lane);
                grid_sync(true, false);
                if (main_kv_i8) {
                    phase_kv_quant_i8_g32(st, lay, new_rows, row_start, cta, mega_ctas, wave, lane);
                    grid_sync(true, false);
                }
                if (tid == 0u) {
                    if ((lay->flags & HIX2_DS41_LAY_IS_INDEX_SOURCE) != 0u) schedule_v6(kSiteIdxWqB, kPhIdxScore);
                    else lp.phase = kPhMlaSplitK;
                }
                break;
            }
            case kPhIdxScore: {
                G_CPTR(Hix2Ds41MegaLayerDesc) lay = layer_ptr(st, hix2_uniform_u32<true>(lp.layer_idx));
                phase_indexer_score(st, lay, m_tokens, pos_start, cta, mega_ctas, tid, wave, lane, smem.idx_sc.s_q, smem.idx_sc.s_w);
                grid_sync(true, false);
                if (tid == 0u) lp.phase = kPhIdxTopk;
                break;
            }
            case kPhIdxTopk: {
                G_CPTR(Hix2Ds41MegaLayerDesc) lay = layer_ptr(st, hix2_uniform_u32<true>(lp.layer_idx));
                phase_indexer_topk_2pass_radix<MaxM>(st, lay, m_tokens, pos_start, cta, mega_ctas, tid, smem);
                if constexpr (EnableProfile) prof_mark(st->profile_va, 4u, cta, tid);
                grid_sync(true, false);
                if (tid == 0u) lp.phase = kPhMlaSplitK;
                break;
            }
            case kPhMlaSplitK: {
                G_CPTR(Hix2Ds41MegaLayerDesc) lay = layer_ptr(st, hix2_uniform_u32<true>(lp.layer_idx));
                if ((st->state_flags & HIX2_DS41_ST_MAIN_KV_I8) != 0u) {
                    phase_mla_splitk_mqa8<true, MaxM>(st, lay, m_tokens, pos_start, cta, mega_ctas, wave, lane, smem);
                } else {
                    phase_mla_splitk_mqa8<false, MaxM>(st, lay, m_tokens, pos_start, cta, mega_ctas, wave, lane, smem);
                }
                grid_sync(true, false);
                if (tid == 0u) lp.phase = kPhMlaReduce;
                break;
            }
            case kPhMlaReduce: {
                G_CPTR(Hix2Ds41MegaLayerDesc) lay = layer_ptr(st, hix2_uniform_u32<true>(lp.layer_idx));
                phase_mla_reduce_invrope_fwht(st, lay, m_tokens, pos_start, cta, mega_ctas, tid, wave, lane, smem.mla.s_red);
                if constexpr (EnableProfile) prof_mark(st->profile_va, 5u, cta, tid);
                grid_sync(true, false);
                if (tid == 0u) lp.phase = kPhWoAPrep;
                break;
            }
            case kPhWoAPrep: {
                const uint32_t og = st->o_groups_local;
                const uint32_t o_grp_in = (st->n_heads_local * st->head_dim) / og;
                if (o_grp_in != st->head_dim || (st->head_dim & 127u) != 0u || st->hi2_rot_in > 128u) {
                    const uint32_t n_rows = m_tokens * og;
                    for (uint32_t r = cta; r < n_rows; r += mega_ctas) {
                        phase_fwht_quant_f16_row(
                            st->o_va, st->x_i8_va, st->x_sc_va, o_grp_in, r, r,
                            0u, st->hi2_rot_in, st->hi2_col_seed, tid, wave, lane, smem.red);
                    }
                    grid_sync(true, false);
                }
                if (tid == 0u) schedule_v6(kSiteWoA, kPhWoQuant);
                break;
            }
            case kPhWoQuant: {
                G_CPTR(Hix2Ds41MegaLayerDesc) lay = layer_ptr(st, hix2_uniform_u32<true>(lp.layer_idx));
                G_CPTR(Hix2Hi2V6Desc) wob = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay->wo_b_desc_va);
                const uint32_t o_tot = st->o_groups_local * st->o_lora_rank;
                for (uint32_t m = cta; m < m_tokens; m += mega_ctas) {
                    phase_fwht_quant_f16_row(
                        st->grouped_va, st->x_i8_va, st->x_sc_va, o_tot, m, m,
                        wob->col_off, st->hi2_rot_in, st->hi2_col_seed, tid, wave, lane, smem.red);
                }
                if constexpr (IsTp) {
                    if (tid == 0u) {
                        uint32_t ar_mode = p2p_pick_ar_mode(st, m_tokens);
                        if (ar_mode == 1u && (st->hidden_size & 7u) == 0u && ((st->delta_va & 15ull) == 0ull)) {
                            ar_mode = 3u; // fuse 1-hop flat store_nt_u4 push directly into kSiteWoB
                        }
                        lp.p2p_ar1_active = ar_mode;
                        if (ar_mode != 0u) {
                            G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(st->p2p_state_va);
                            const uint32_t next_s = hix2_p2p_next_seq(ps);
                            lp.p2p_seq_ar1 = (ar_mode == 2u) ? (next_s - 1u) : next_s;
                        } else {
                            lp.p2p_seq_ar1 = 0u;
                        }
                    }
                }
                grid_sync(true, false);
                if (tid == 0u) {
                    lp.ar_is_ar2 = 0u;
                    const uint32_t wob_next = (IsTp && lp.p2p_ar1_active == 2u)
                        ? kPhArHierHop1
                        : ((IsTp && lp.p2p_ar1_active == 1u) ? kPhAr1Push : kPhAr1Combine);
                    schedule_v6(kSiteWoB, wob_next);
                }
                break;
            }
            case kPhAr1Push: {
                if constexpr (IsTp) {
                    if (lp.p2p_ar1_active == 1u) {
                        if constexpr (EnableProfile) {
                            if (st->profile_va != 0ull && cta == 0u && tid == 0u) {
                                reinterpret_cast<G_PTR(uint64_t)>(st->profile_va)[22u] -= gpu_wall_clock64();
                            }
                        }
                        phase_ar1_nt_push<IsTp>(st, m_tokens, lp.p2p_seq_ar1, cta, mega_ctas, tid);
                        if constexpr (EnableProfile) {
                            if (st->profile_va != 0ull && cta == 0u && tid == 0u) {
                                const uint64_t t_now = gpu_wall_clock64();
                                G_PTR(uint64_t) prof = reinterpret_cast<G_PTR(uint64_t)>(st->profile_va);
                                prof[22u] += t_now;
                                prof[20u] -= t_now;
                            }
                        }
                    } else if constexpr (EnableProfile) {
                        if (st->profile_va != 0ull && cta == 0u && tid == 0u) {
                            reinterpret_cast<G_PTR(uint64_t)>(st->profile_va)[20u] -= gpu_wall_clock64();
                        }
                    }
                    hix2_mega_p2p_sync_fused(
                        reinterpret_cast<G_PTR(uint32_t)>(st->barrier_ctr_va),
                        reinterpret_cast<G_PTR(uint32_t)>(st->barrier_gen_va),
                        mega_ctas,
                        &lp.step_gen,
                        reinterpret_cast<G_CPTR(Hix2P2pState)>(st->p2p_state_va),
                        lp.p2p_seq_ar1,
                        lp.p2p_timeout_ticks);
                    if constexpr (EnableProfile) {
                        if (st->profile_va != 0ull && cta == 0u && tid == 0u) {
                            reinterpret_cast<G_PTR(uint64_t)>(st->profile_va)[20u] += gpu_wall_clock64();
                        }
                    }
                }
                if (tid == 0u) lp.phase = kPhAr1Combine;
                break;
            }
            case kPhArHierHop1: {
                if constexpr (IsTp) {
                    const uint32_t seq_b = (lp.ar_is_ar2 != 0u) ? lp.p2p_seq_ar2 : lp.p2p_seq_ar1;
                    const uint32_t mask = phase_ar_hier_hop1(st, m_tokens, seq_b, cta, mega_ctas, tid);
                    G_CPTR(Hix2Ds41MegaState) st_s = reinterpret_cast<G_CPTR(Hix2Ds41MegaState)>(hix2_uniform_u64<false>(lp.state_va));
                    if constexpr (EnableProfile) {
                        if (mask != 0u && st_s->profile_va != 0ull && cta == 0u && tid == 0u) {
                            reinterpret_cast<G_PTR(uint64_t)>(st_s->profile_va)[(lp.ar_is_ar2 != 0u) ? 21u : 20u] -= gpu_wall_clock64();
                        }
                    }
                    const bool aborted = (mask != 0u) && hix2_mega_p2p_sync_mask_fused(
                        reinterpret_cast<G_PTR(uint32_t)>(st_s->barrier_ctr_va),
                        reinterpret_cast<G_PTR(uint32_t)>(st_s->barrier_gen_va),
                        hix2_uniform_u32<false>(lp.mega_ctas),
                        &lp.step_gen,
                        reinterpret_cast<G_CPTR(Hix2P2pState)>(st_s->p2p_state_va),
                        seq_b + 1u, mask, lp.p2p_timeout_ticks);
                    if constexpr (EnableProfile) {
                        if (mask != 0u && st_s->profile_va != 0ull && cta == 0u && tid == 0u) {
                            reinterpret_cast<G_PTR(uint64_t)>(st_s->profile_va)[(lp.ar_is_ar2 != 0u) ? 21u : 20u] += gpu_wall_clock64();
                        }
                    }
                    if (tid == 0u) lp.phase = aborted ? kPhDone : kPhArHierHop2;
                } else {
                    if (tid == 0u) lp.phase = kPhDone;
                }
                break;
            }
            case kPhArHierHop2: {
                if constexpr (IsTp) {
                    const uint32_t seq_b = (lp.ar_is_ar2 != 0u) ? lp.p2p_seq_ar2 : lp.p2p_seq_ar1;
                    const uint32_t mask = phase_ar_hier_hop2(st, m_tokens, seq_b, cta, mega_ctas, tid);
                    G_CPTR(Hix2Ds41MegaState) st_s = reinterpret_cast<G_CPTR(Hix2Ds41MegaState)>(hix2_uniform_u64<false>(lp.state_va));
                    if constexpr (EnableProfile) {
                        if (mask != 0u && st_s->profile_va != 0ull && cta == 0u && tid == 0u) {
                            reinterpret_cast<G_PTR(uint64_t)>(st_s->profile_va)[(lp.ar_is_ar2 != 0u) ? 21u : 20u] -= gpu_wall_clock64();
                        }
                    }
                    const bool aborted = (mask != 0u) && hix2_mega_p2p_sync_mask_fused(
                        reinterpret_cast<G_PTR(uint32_t)>(st_s->barrier_ctr_va),
                        reinterpret_cast<G_PTR(uint32_t)>(st_s->barrier_gen_va),
                        hix2_uniform_u32<false>(lp.mega_ctas),
                        &lp.step_gen,
                        reinterpret_cast<G_CPTR(Hix2P2pState)>(st_s->p2p_state_va),
                        seq_b + 2u, mask, lp.p2p_timeout_ticks);
                    if constexpr (EnableProfile) {
                        if (mask != 0u && st_s->profile_va != 0ull && cta == 0u && tid == 0u) {
                            reinterpret_cast<G_PTR(uint64_t)>(st_s->profile_va)[(lp.ar_is_ar2 != 0u) ? 21u : 20u] += gpu_wall_clock64();
                        }
                    }
                    if (tid == 0u) lp.phase = aborted ? kPhDone : kPhArHierHop3;
                } else {
                    if (tid == 0u) lp.phase = kPhDone;
                }
                break;
            }
            case kPhArHierHop3: {
                if constexpr (IsTp) {
                    const uint32_t seq_b = (lp.ar_is_ar2 != 0u) ? lp.p2p_seq_ar2 : lp.p2p_seq_ar1;
                    const uint32_t mask = phase_ar_hier_hop3(st, m_tokens, seq_b, cta, mega_ctas, tid);
                    G_CPTR(Hix2Ds41MegaState) st_s = reinterpret_cast<G_CPTR(Hix2Ds41MegaState)>(hix2_uniform_u64<false>(lp.state_va));
                    if constexpr (EnableProfile) {
                        if (mask != 0u && st_s->profile_va != 0ull && cta == 0u && tid == 0u) {
                            reinterpret_cast<G_PTR(uint64_t)>(st_s->profile_va)[(lp.ar_is_ar2 != 0u) ? 21u : 20u] -= gpu_wall_clock64();
                        }
                    }
                    const bool aborted = (mask != 0u) && hix2_mega_p2p_sync_mask_fused(
                        reinterpret_cast<G_PTR(uint32_t)>(st_s->barrier_ctr_va),
                        reinterpret_cast<G_PTR(uint32_t)>(st_s->barrier_gen_va),
                        hix2_uniform_u32<false>(lp.mega_ctas),
                        &lp.step_gen,
                        reinterpret_cast<G_CPTR(Hix2P2pState)>(st_s->p2p_state_va),
                        seq_b + 3u, mask, lp.p2p_timeout_ticks);
                    if constexpr (EnableProfile) {
                        if (mask != 0u && st_s->profile_va != 0ull && cta == 0u && tid == 0u) {
                            reinterpret_cast<G_PTR(uint64_t)>(st_s->profile_va)[(lp.ar_is_ar2 != 0u) ? 21u : 20u] += gpu_wall_clock64();
                        }
                    }
                    if (tid == 0u) lp.phase = aborted ? kPhDone : kPhAr1Combine;
                } else {
                    if (tid == 0u) lp.phase = kPhDone;
                }
                break;
            }
            case kPhAr1Combine:
            case kPhAr2Combine: {
                const bool is_ar2 = (lp.ar_is_ar2 != 0u);
                const uint64_t g_va = is_ar2 ? st->prev_gates_va : st->gates_va;
                const uint32_t ar_seq = is_ar2 ? lp.p2p_seq_ar2 : lp.p2p_seq_ar1;
                const uint32_t ar_mode = is_ar2 ? lp.p2p_ar2_active : lp.p2p_ar1_active;
                phase_ar_mhc_combine_fused<IsTp>(st, g_va, m_tokens, ar_seq, ar_mode, cta, mega_ctas, tid);
                if constexpr (EnableProfile) prof_mark(st->profile_va, is_ar2 ? 7u : 6u, cta, tid);
                grid_sync(true, false);
                if (tid == 0u) {
                    if (is_ar2) {
                        lp.has_prev = 1u;
                        const uint32_t next_l = lp.layer_idx + 1u;
                        lp.layer_idx = next_l;
                        lp.phase = (next_l < lp.layer_end) ? kPhEngram : (lp.run_lm ? kPhFinalCollapse : kPhDone);
                    } else {
                        lp.phase = kPhFfnMhcPart;
                    }
                }
                break;
            }
            case kPhFfnMhcPart: {
                G_CPTR(Hix2Ds41MegaLayerDesc) lay = layer_ptr(st, hix2_uniform_u32<true>(lp.layer_idx));
                phase_mhc_proj_part<MaxM>(st, lay->hc_ffn_fn_va, m_tokens, cta, mega_ctas, tid, wave, lane, smem.mhc.red);
                grid_sync(true, false);
                if (tid == 0u) lp.phase = kPhFfnMhcNorm;
                break;
            }
            case kPhFfnMhcNorm: {
                G_CPTR(Hix2Ds41MegaLayerDesc) lay = layer_ptr(st, hix2_uniform_u32<true>(lp.layer_idx));
                for (uint32_t m = cta; m < m_tokens; m += mega_ctas) {
                    mhc_sinkhorn20_redundant(st, lay->hc_ffn_base_va, lay->hc_ffn_scale_va, st->prev_gates_va, m, tid, smem.mhc.proj);
                    G_CPTR(float) prev_g = reinterpret_cast<G_CPTR(float)>(st->gates_va) + static_cast<uint64_t>(m) * 24u;
                    float pm[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) pm[i] = prev_g[i];
                    phase_rmsnorm_fwht_i8_row(
                        st->res_va, lay->ffn_norm_va, (lay->flags & HIX2_DS41_LAY_FFN_NORM_BF16) != 0u,
                        true, true, pm,
                        st->norm_out_va, st->x_i8_va, st->x_sc_va,
                        st->hidden_size, st->hc_count, m, 0u, st->hi2_rot_in, st->hi2_col_seed,
                        st->rms_eps, tid, wave, lane, smem.mhc.red);
                }
                grid_sync(true, false);
                if (tid == 0u) lp.phase = kPhRouterScore;
                break;
            }
            case kPhRouterScore: {
                G_CPTR(Hix2Ds41MegaLayerDesc) lay = layer_ptr(st, hix2_uniform_u32<true>(lp.layer_idx));
                phase_router_score_f4<MaxM>(st, lay, m_tokens, cta, mega_ctas, wave, lane);
                grid_sync(true, false);
                if (tid == 0u) lp.phase = kPhRouterSelect;
                break;
            }
            case kPhRouterSelect: {
                G_CPTR(Hix2Ds41MegaLayerDesc) lay = layer_ptr(st, hix2_uniform_u32<true>(lp.layer_idx));
                phase_router_topk_ep_filter(
                    st, lay, m_tokens, cta, mega_ctas, tid,
                    smem.router.s_score, smem.router.s_choice, smem.router.s_val, smem.router.s_idx);
                grid_sync(true, false);
                if (tid == 0u) schedule_v6(kSiteMoeW13, kPhMoeQuant);
                break;
            }
            case kPhMoeQuant: {
                G_CPTR(Hix2Ds41MegaLayerDesc) lay = layer_ptr(st, hix2_uniform_u32<true>(lp.layer_idx));
                const uint32_t pairs = m_tokens * st->top_k;
                const uint32_t inter = st->moe_inter_local;
                G_CPTR(int32_t) rids = reinterpret_cast<G_CPTR(int32_t)>(st->router_ids_va);
                G_CPTR(Hix2Hi2V6Desc) w2_descs = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay->moe_w2_descs_va);
                for (uint32_t p = cta; p < pairs; p += mega_ctas) {
                    const uint32_t eid = static_cast<uint32_t>(rids[p]);
                    if (eid == kSkipEid || eid >= st->n_experts_local) continue;
                    const uint32_t e_inter = w2_descs[eid].k_cols;
                    const uint32_t e_col_off = w2_descs[eid].col_off;
                    phase_swiglu_fwht_quant_f16_row(
                        st->gate_buf_va, st->up_buf_va, st->x_i8_va, st->x_sc_va, e_inter, p, p,
                        e_col_off, st->hi2_rot_in, st->hi2_col_seed, st->swiglu_limit, tid, wave, lane, smem.red, inter);
                }
                if ((lay->flags & HIX2_DS41_LAY_SHARED_ACTIVE) != 0u) {
                    const uint32_t sh_inter = st->shared_inter_local; // exact TP=2 1152 = 9 * 128
                    const uint32_t sh_col_off = (lay->shared_w2_desc_va != 0ull)
                        ? reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay->shared_w2_desc_va)->col_off
                        : st->shared_w2_col_off;
                    for (uint32_t m = cta; m < m_tokens; m += mega_ctas) {
                        phase_swiglu_fwht_quant_f16_row(
                            st->delta_va, st->shared_out_va, st->x_i8_alt_va, st->x_sc_alt_va, sh_inter, m, m,
                            sh_col_off, st->hi2_rot_in, st->hi2_col_seed, st->swiglu_limit, tid, wave, lane, smem.red);
                    }
                }
                if constexpr (IsTp) {
                    if (tid == 0u) {
                        const uint32_t ar_mode = p2p_pick_ar_mode(st, m_tokens);
                        lp.p2p_ar2_active = ar_mode;
                        if (ar_mode != 0u) {
                            G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(st->p2p_state_va);
                            const uint32_t next_s = hix2_p2p_next_seq(ps);
                            lp.p2p_seq_ar2 = (ar_mode == 2u) ? (next_s - 1u) : next_s;
                        } else {
                            lp.p2p_seq_ar2 = 0u;
                        }
                    }
                }
                grid_sync(true, false);
                if (tid == 0u) schedule_v6(kSiteMoeW2, kPhMoeAccumPush);
                break;
            }
            case kPhMoeAccumPush: {
                G_CPTR(Hix2Ds41MegaLayerDesc) lay = layer_ptr(st, hix2_uniform_u32<true>(lp.layer_idx));
                if constexpr (EnableProfile) {
                    if (st->profile_va != 0ull && cta == 0u && tid == 0u) {
                        reinterpret_cast<G_PTR(uint64_t)>(st->profile_va)[23u] -= gpu_wall_clock64();
                    }
                }
                phase_moe_accum_nt_push<IsTp>(st, lay, m_tokens, lp.p2p_seq_ar2, lp.p2p_ar2_active, cta, mega_ctas, tid);
                if constexpr (EnableProfile) {
                    if (st->profile_va != 0ull && cta == 0u && tid == 0u) {
                        reinterpret_cast<G_PTR(uint64_t)>(st->profile_va)[23u] += gpu_wall_clock64();
                    }
                }
                if constexpr (IsTp) {
                    if (lp.p2p_ar2_active == 1u) {
                        if constexpr (EnableProfile) {
                            if (st->profile_va != 0ull && cta == 0u && tid == 0u) {
                                reinterpret_cast<G_PTR(uint64_t)>(st->profile_va)[21u] -= gpu_wall_clock64();
                            }
                        }
                        hix2_mega_p2p_sync_fused(
                            reinterpret_cast<G_PTR(uint32_t)>(st->barrier_ctr_va),
                            reinterpret_cast<G_PTR(uint32_t)>(st->barrier_gen_va),
                            mega_ctas,
                            &lp.step_gen,
                            reinterpret_cast<G_CPTR(Hix2P2pState)>(st->p2p_state_va),
                            lp.p2p_seq_ar2,
                            lp.p2p_timeout_ticks);
                        if constexpr (EnableProfile) {
                            if (st->profile_va != 0ull && cta == 0u && tid == 0u) {
                                reinterpret_cast<G_PTR(uint64_t)>(st->profile_va)[21u] += gpu_wall_clock64();
                            }
                        }
                    } else if (lp.p2p_ar2_active != 2u) {
                        grid_sync(true, false);
                    }
                } else {
                    grid_sync(true, false);
                }
                if (tid == 0u) {
                    lp.ar_is_ar2 = 1u;
                    lp.phase = (IsTp && lp.p2p_ar2_active == 2u) ? kPhArHierHop1 : kPhAr1Combine;
                }
                break;
            }
            case kPhFinalCollapse: {
                const uint32_t n_out = hix2_uniform_u32<false>(lp.lm_n_out);
                const uint32_t m_off = (n_out > 1u) ? 0u : (m_tokens - 1u);
                phase_final_collapse_norm(st, n_out, m_off, lp.has_prev != 0u, cta, mega_ctas, tid, wave, lane, smem.red);
                if (st->head_desc_va != 0ull) {
                    grid_sync(true, false);
                    for (uint32_t oi = cta; oi < n_out; oi += mega_ctas) {
                        phase_fwht_quant_f16_row(
                            st->final_h_va, st->x_i8_va, st->x_sc_va, st->hidden_size, oi, oi,
                            0u, st->hi2_rot_in, st->hi2_col_seed, tid, wave, lane, smem.red);
                    }
                }
                grid_sync(true, false);
                if (tid == 0u) {
                    if (st->head_desc_va != 0ull) schedule_v6(kSiteLmHead, kPhLmFinish);
                    else lp.phase = kPhLmHeadDense;
                }
                break;
            }
            case kPhLmHeadDense: {
                const uint32_t n_out = hix2_uniform_u32<false>(lp.lm_n_out);
                phase_lm_head_dense_top1<MaxM>(
                    st, n_out, lp.need_full_logits != 0u, cta, mega_ctas, tid, wave, lane, smem);
                if constexpr (EnableProfile) prof_mark(st->profile_va, 8u, cta, tid);
                grid_sync(true, false);
                if (tid == 0u) lp.phase = kPhLmFinish;
                break;
            }
            case kPhLmFinish: {
                if (cta == 0u) {
                    const uint32_t n_out = hix2_uniform_u32<false>(lp.lm_n_out);
                    G_CPTR(float) av = reinterpret_cast<G_CPTR(float)>(st->argmax_val_va);
                    G_CPTR(uint32_t) ai = reinterpret_cast<G_CPTR(uint32_t)>(st->argmax_idx_va);
                    if (tid < n_out) {
                        const uint64_t off = static_cast<uint64_t>(tid) * mega_ctas;
                        float gv = hix2_load_f32_glc(&av[off]);
                        uint32_t gi = hix2_load_u32_glc(&ai[off]);
                        for (uint32_t c = 1u; c < mega_ctas; ++c) {
                            const float cv = hix2_load_f32_glc(&av[off + c]);
                            const uint32_t ci = hix2_load_u32_glc(&ai[off + c]);
                            if (cv > gv || (cv == gv && ci < gi)) { gv = cv; gi = ci; }
                        }
                        smem.lm.tp_val[tid] = gv;
                        smem.lm.tp_in_idx[tid] = gi;
                    }
                    __syncthreads();
                    bool p2p_err = false;
                    if constexpr (IsTp) {
                        if (st->p2p_state_va != 0ull &&
                            (st->state_flags & HIX2_DS41_ST_HEAD_SHARDED) != 0u &&
                            st->tp_world > 1u) {
                            p2p_err = hix2_p2p_argmax_m_cta0(
                                reinterpret_cast<G_CPTR(Hix2P2pState)>(st->p2p_state_va),
                                smem.lm.tp_val, smem.lm.tp_in_idx, n_out, tid, &smem.lm.timed_out, smem.lm.tp_out_idx);
                        } else if (tid < n_out) {
                            smem.lm.tp_out_idx[tid] = smem.lm.tp_in_idx[tid];
                        }
                    }
                    __syncthreads();
                    if (tid == 0u) {
                        G_PTR(Hix2Ds41StepPacket) pkt = reinterpret_cast<G_PTR(Hix2Ds41StepPacket)>(st->step_pkt_va);
                        for (uint32_t t = 0u; t < n_out; ++t) {
                            pkt->preds[t] = IsTp ? smem.lm.tp_out_idx[t] : smem.lm.tp_in_idx[t];
                        }
                        pkt->status = (p2p_err || hix2_mega_sync_aborted(lp.step_gen))
                            ? HIX2_DS41_MEGA_STATUS_ABORT
                            : HIX2_DS41_MEGA_STATUS_OK;
                        pkt->step_cycles = gpu_wall_clock64() - lp.t0_clk;
                        asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt_vscnt null, 0" ::: "memory");
                        __hip_atomic_store(&pkt->done_seq, lp.seen_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    }
                }
                if (tid == 0u) lp.phase = kPhDone;
                break;
            }
            default: {
                if (tid == 0u) lp.phase = kPhDone;
                break;
            }
        }
        __syncthreads();
    }

    if (__builtin_expect(hix2_mega_sync_aborted(lp.step_gen), 0)) {
        if (hix2_uniform_u32<true>(lp.cta) == 0u && tid0 == 0u) {
            G_CPTR(Hix2Ds41MegaState) st_a = reinterpret_cast<G_CPTR(Hix2Ds41MegaState)>(hix2_uniform_u64<true>(lp.state_va));
            G_PTR(Hix2Ds41StepPacket) pkt = reinterpret_cast<G_PTR(Hix2Ds41StepPacket)>(st_a->step_pkt_va);
            pkt->status = HIX2_DS41_MEGA_STATUS_ABORT;
            pkt->step_cycles = gpu_wall_clock64() - lp.t0_clk;
            asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt_vscnt null, 0" ::: "memory");
            __hip_atomic_store(&pkt->done_seq, lp.seen_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

} // namespace

HIX2_DS41_MEGA_KERNEL(hix2_dsv41_decode_megakernel_v6, Hix2Ds41MegaLaunchArgs, launch_args) {
    dsv41_megakernel_body<false, 1u, false, false, ds41_mega::kSliceAll>(launch_args.state_va);
}

HIX2_DS41_MEGA_KERNEL(hix2_dsv41_decode_megakernel_v6_tp, Hix2Ds41MegaLaunchArgs, launch_args) {
    dsv41_megakernel_body<false, 1u, true, true, ds41_mega::kSliceAll>(launch_args.state_va);
}

HIX2_DS41_MEGA_KERNEL(hix2_dsv41_decode_slice_v6_tp, Hix2Ds41MegaSliceArgs, slice_args) {
    dsv41_megakernel_body<false, 1u, true, false, ds41_mega::kSliceDynamic>(
        slice_args.state_va,
        slice_args.layer_begin,
        slice_args.layer_end,
        slice_args.slice_kind,
        slice_args.flags);
}

HIX2_DS41_MEGA_KERNEL(hix2_dsv41_verify_megakernel_v6_tp_m6, Hix2Ds41MegaLaunchArgs, launch_args) {
    dsv41_megakernel_body<true, 6u, true, true, ds41_mega::kSliceAll>(launch_args.state_va);
}

HIX2_DS41_MEGA_KERNEL(hix2_dsv41_verify_megakernel_v6_tp_m8, Hix2Ds41MegaLaunchArgs, launch_args) {
    dsv41_megakernel_body<true, 8u, true, false, ds41_mega::kSliceAll>(launch_args.state_va);
}

HIX2_DS41_MEGA_KERNEL(hix2_dsv41_verify_slice_v6_tp_m6, Hix2Ds41MegaSliceArgs, slice_args) {
    dsv41_megakernel_body<true, 6u, true, false, ds41_mega::kSliceDynamic>(
        slice_args.state_va,
        slice_args.layer_begin,
        slice_args.layer_end,
        slice_args.slice_kind,
        slice_args.flags);
}

HIX2_DS41_MEGA_KERNEL(hix2_dsv41_verify_slice_v6_tp_m8, Hix2Ds41MegaSliceArgs, slice_args) {
    dsv41_megakernel_body<true, 8u, true, false, ds41_mega::kSliceDynamic>(
        slice_args.state_va,
        slice_args.layer_begin,
        slice_args.layer_end,
        slice_args.slice_kind,
        slice_args.flags);
}
