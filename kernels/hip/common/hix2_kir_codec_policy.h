#pragma once
// HIX2-KIR Pillar 4 — Compile-Time Codec Policy Helpers
//
// Zero runtime `switch (cid)` inside inner K-loops; every policy and helper
// resolves 100% at compile time to preserve exact Wave32 VGPR / occupancy caps
// across gfx1011, gfx1030, and gfx1100.

#include "hix2_kir_mma.h"
#include "hix2_kir_quant.h"

namespace hix2_kir {

__device__ __forceinline__ int32_t kir_dot16_u4(const uint32_t (&q)[4], uint4 xv) {
    int32_t d = kir_dot4_i8(q[0], xv.x, 0);
    d = kir_dot4_i8(q[1], xv.y, d);
    d = kir_dot4_i8(q[2], xv.z, d);
    d = kir_dot4_i8(q[3], xv.w, d);
    return d;
}

__device__ __forceinline__ void kir_quant_store_elem(
    uint64_t out_va, uint64_t off, uint32_t out_f32, float v) {
    if (out_f32 != 0u) {
        reinterpret_cast<G_PTR(float)>(out_va)[off] = v;
    } else {
        reinterpret_cast<G_PTR(uint16_t)>(out_va)[off] = hix2_f2h_bits(v);
    }
}

__device__ __forceinline__ int32_t kir_resolve_local_eid(
    int32_t eid_raw, uint32_t packed_expert_mod) {
    if (eid_raw < 0) return -1;
    const uint32_t exp_mod = packed_expert_mod & 0xFFFFu;
    const uint32_t ep_world = (packed_expert_mod >> 16) & 0xFFu;
    const uint32_t ep_rank = (packed_expert_mod >> 24) & 0xFFu;
    const uint32_t eid_u = (exp_mod > 0u)
        ? (static_cast<uint32_t>(eid_raw) % exp_mod)
        : static_cast<uint32_t>(eid_raw);
    if (ep_world > 1u && exp_mod > 0u) {
        if ((eid_u % ep_world) != ep_rank) return -1;
        return static_cast<int32_t>(eid_u / ep_world);
    }
    return static_cast<int32_t>(eid_u);
}

// Compile-time unroll-2 / unroll-1 Wave32 K-tile dot loop (zero branch overhead).
template <bool Unroll2, typename StepKtFn>
__device__ __forceinline__ void kir_wave32_kt_loop(
    uint32_t kt_begin,
    uint32_t kt_end,
    uint32_t kt_stride,
    StepKtFn&& step_kt) {
    if constexpr (Unroll2) {
        uint32_t kt = kt_begin;
        for (; kt + kt_stride < kt_end; kt += 2u * kt_stride) {
            step_kt(kt);
            step_kt(kt + kt_stride);
        }
        if (kt < kt_end) {
            step_kt(kt);
        }
    } else {
        #pragma unroll 1
        for (uint32_t kt = kt_begin; kt < kt_end; kt += kt_stride) {
            step_kt(kt);
        }
    }
}

// Shared descriptor & expert-route resolver for FITQ v1/v2 GEMV kernels.
template <typename ArgsT, typename DescT, typename MatchFn>
__device__ __forceinline__ bool kir_fitq_gemv_resolve_desc(
    const ArgsT& args,
    uint32_t rt,
    uint32_t pid,
    G_CPTR(DescT)& desc,
    uint32_t& xrow,
    uint32_t& code_out,
    MatchFn&& match_fn) {
    if (pid >= args.m_tokens) return false;
    desc = reinterpret_cast<G_CPTR(DescT)>(args.desc_va);
    xrow = pid;
    if (args.router_ids_va != 0ull) {
        const int32_t raw_eid = static_cast<int32_t>(
            hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid]));
        const int32_t eid = kir_resolve_local_eid(raw_eid, args.expert_mod);
        if (eid < 0) return false;
        desc = &desc[static_cast<uint32_t>(eid)];
        xrow = hix2_readfirst_u32((args.x_src_div > 1u) ? (pid / args.x_src_div) : pid);
    }
    code_out = hix2_readfirst_u32(desc->code);
    if (!match_fn(code_out)) return false;
    return rt < ((desc->r_total + 63u) >> 6);
}

// Shared MoE CTA / dense 2D serpentine rasterized tile setup for FITQ v1/v2 GEMM.
template <uint32_t BM, uint32_t BN, typename ArgsT, typename DescT, typename MatchFn>
__device__ __forceinline__ bool kir_fitq_gemm_setup_cta(
    const ArgsT& args,
    bool is_moe,
    uint32_t& eid,
    uint32_t& start,
    uint32_t& count,
    uint32_t& rt,
    G_CPTR(DescT)& desc,
    uint32_t& code_out,
    MatchFn&& match_fn) {
    rt = static_cast<uint32_t>(blockIdx.y);
    if (is_moe) {
        const uint32_t n_ctas = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_ctas_va));
        if (static_cast<uint32_t>(blockIdx.x) >= n_ctas) return false;
        const Hix2MoeCtaInfo ci = reinterpret_cast<G_CPTR(Hix2MoeCtaInfo)>(args.cta_info_va)[blockIdx.x];
        eid = (args.expert_mod > 0u) ? (static_cast<uint32_t>(ci.eid) % args.expert_mod) : 0u;
        start = static_cast<uint32_t>(ci.start);
        count = static_cast<uint32_t>(ci.count);
        if (count == 0u) return false;
        if (count > BM) count = BM;
    } else {
        uint32_t bm = static_cast<uint32_t>(blockIdx.x);
        const uint32_t ntm = (BM == 16u) ? ((args.pairs + 15u) >> 4)
            : ((BM == 32u) ? ((args.pairs + 31u) >> 5) : ((args.pairs + 63u) >> 6));
        const uint32_t ntn = static_cast<uint32_t>(gridDim.y);
        kir_rasterize_2d_serpentine<kTargetArch.default_rast_m(8, 4)>(bm, rt, ntm, ntn);
        const uint32_t m0 = bm * BM;
        if (m0 >= args.pairs) return false;
        start = m0;
        const uint32_t rem = args.pairs - m0;
        count = (rem < BM) ? rem : BM;
    }
    desc = reinterpret_cast<G_CPTR(DescT)>(args.descs_va) + eid;
    code_out = hix2_readfirst_u32(desc->code);
    if (!match_fn(code_out)) return false;
    const uint32_t n_rt_cta = (BN == 128u) ? ((desc->r_total + 127u) >> 7) : ((desc->r_total + 63u) >> 6);
    return rt < n_rt_cta;
}

template <uint32_t BM, typename ArgsT>
__device__ __forceinline__ void kir_fitq_gemm_stage_meta(
    const ArgsT& args,
    bool is_moe,
    uint32_t tid,
    uint32_t start,
    uint32_t count,
    uint32_t (&out_pid_lds)[BM],
    uint32_t (&src_row_lds)[BM],
    float (&x_sc_lds)[BM],
    int32_t (&x_sum_lds)[BM]) {
    if (tid < BM) {
        if (tid < count) {
            const uint32_t pid = is_moe
                ? reinterpret_cast<G_CPTR(uint32_t)>(args.sorted_ids_va)[start + tid]
                : (start + tid);
            const uint32_t sr = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
            out_pid_lds[tid] = pid;
            src_row_lds[tid] = sr;
            x_sc_lds[tid] = reinterpret_cast<G_CPTR(float)>(args.x_sc_va)[sr];
            x_sum_lds[tid] = reinterpret_cast<G_CPTR(int32_t)>(args.x_sum_va)[sr];
        } else {
            out_pid_lds[tid] = 0u;
            src_row_lds[tid] = 0u;
            x_sc_lds[tid] = 0.0f;
            x_sum_lds[tid] = 0;
        }
    }
    __syncthreads();
}

} // namespace hix2_kir
