#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_kir_moe_router.h"

static constexpr int kWave = 32;
static constexpr int kRouterThreads = 128;
static constexpr int kRouterWaves = kRouterThreads / kWave;
static constexpr int kSwiGluThreads = 256;

#define f2h_bits hix2_f2h_bits
#define h_bits2f hix2_h_bits2f
#define wave_sum hix2_wave_sum_f32

extern "C" __global__ __launch_bounds__(kRouterThreads)
void hix2_moe_router_topk8_f32(
    const uint16_t* __restrict__ x,
    const float* __restrict__ w_router,
    const float* __restrict__ bias,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    uint32_t m_tokens,
    uint32_t hidden_size,
    uint32_t num_experts,
    uint32_t top_k,
    float route_scale,
    uint32_t pad) {
    (void)pad;
    __shared__ __attribute__((aligned(16))) uint16_t lds_x[4096];
    __shared__ float lds_scores[256];

    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= m_tokens || num_experts == 0u || num_experts > 256u || top_k == 0u || top_k > num_experts) {
        return;
    }
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & (kWave - 1u);
    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(reinterpret_cast<uint64_t>(x)) + static_cast<uint64_t>(t) * hidden_size;

    if (hidden_size <= 4096u) {
        if ((hidden_size & 7u) == 0u && (reinterpret_cast<uint64_t>(x_row) & 15ull) == 0ull) {
            const uint32_t h8 = hidden_size >> 3;
            G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_row);
            uint4* lx4 = reinterpret_cast<uint4*>(lds_x);
            for (uint32_t i = tid; i < h8; i += kRouterThreads) {
                lx4[i] = x4[i];
            }
        } else {
            for (uint32_t h = tid; h < hidden_size; h += kRouterThreads) {
                lds_x[h] = x_row[h];
            }
        }
        __syncthreads();
        hix2_kir_moe_router::sigmoid_router_scores_wave<true>(
            lds_x, reinterpret_cast<uint64_t>(w_router), lds_scores,
            hidden_size, num_experts, wave, kRouterWaves, lane);
    } else {
        hix2_kir_moe_router::sigmoid_router_scores_wave<false>(
            x_row, reinterpret_cast<uint64_t>(w_router), lds_scores,
            hidden_size, num_experts, wave, kRouterWaves, lane);
    }
    __syncthreads();

    if (wave == 0u) {
        G_CPTR(float) bias_g = reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(bias));
        const uint64_t out_off = static_cast<uint64_t>(t) * top_k;
        G_PTR(uint32_t) out_ids_g = reinterpret_cast<G_PTR(uint32_t)>(reinterpret_cast<uint64_t>(out_ids)) + out_off;
        G_PTR(float) out_wts_g = reinterpret_cast<G_PTR(float)>(reinterpret_cast<uint64_t>(out_weights)) + out_off;
        hix2_kir_moe_router::topk_select_reg_wave32<true, true>(
            lds_scores, bias_g, out_ids_g, out_wts_g, num_experts, top_k, lane, 0u, route_scale);
    }
}

extern "C" __global__ __launch_bounds__(kSwiGluThreads)
void hix2_softcapped_swiglu_f16(
    const uint16_t* __restrict__ gate_up,
    uint16_t* __restrict__ out,
    uint32_t n_rows,
    uint32_t inter_size,
    float gate_cap,
    float up_cap) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * kSwiGluThreads + static_cast<uint64_t>(threadIdx.x);
    const uint64_t total = static_cast<uint64_t>(n_rows) * inter_size;
    if (idx >= total) {
        return;
    }
    const uint64_t row = idx / inter_size;
    const uint64_t col = idx - row * inter_size;
    G_CPTR(uint16_t) gu_g = reinterpret_cast<G_CPTR(uint16_t)>(reinterpret_cast<uint64_t>(gate_up));
    G_PTR(uint16_t) out_g = reinterpret_cast<G_PTR(uint16_t)>(reinterpret_cast<uint64_t>(out));
    const float g = h_bits2f(gu_g[row * (2u * inter_size) + col]);
    const float u = h_bits2f(gu_g[row * (2u * inter_size) + inter_size + col]);
    const float y = (tanhf(g / gate_cap) * gate_cap) * (1.0f / (1.0f + expf(-g))) * (tanhf(u / up_cap) * up_cap);
    out_g[idx] = f2h_bits(y);
}

// Groups router_ids[m_batch * top_k] into Hix2MoeUniqueGroup chunks (max 8 pairs per group)
// for hix2_fitq2_<code>_gemv_a8_grouped[_m4]. Routed through hix2-kir (zero atomics, deterministic order).
extern "C" __global__ __launch_bounds__(256)
void hix2_build_moe_unique_groups(
    const uint32_t* __restrict__ router_ids,
    Hix2MoeUniqueGroup* __restrict__ groups_out,
    uint32_t* __restrict__ num_uniq_out,
    uint32_t m_batch,
    uint32_t top_k,
    uint32_t expert_mod,
    uint32_t max_groups) {
    constexpr uint32_t kThreads = 256u;
    constexpr uint32_t kWaves = kThreads / hix2_kir::kTargetArch.wave_size;
    __shared__ uint32_t lds_rids[kThreads];
    __shared__ uint32_t lds_wave_totals[kWaves];

    hix2_kir_moe_router::build_moe_unique_groups_cta<kThreads>(
        static_cast<uint32_t>(threadIdx.x),
        reinterpret_cast<G_CPTR(uint32_t)>(reinterpret_cast<uint64_t>(router_ids)),
        reinterpret_cast<G_PTR(Hix2MoeUniqueGroup)>(reinterpret_cast<uint64_t>(groups_out)),
        reinterpret_cast<G_PTR(uint32_t)>(reinterpret_cast<uint64_t>(num_uniq_out)),
        m_batch,
        top_k,
        expert_mod,
        max_groups,
        lds_rids,
        lds_wave_totals);
}
