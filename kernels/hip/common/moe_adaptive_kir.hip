// HIX2-KIR Wave32 Adaptive MoE Expert Skipping (ACE / ASET) kernel entry point.
// Graph-capturable: fixed block=64 (2 waves = 2 tokens/CTA), zero LDS, zero spills, zero flat_*.
#include "hix2_kir_moe_adaptive.h"

extern "C" __global__ __launch_bounds__(64)
void hix2_moe_adaptive_skip_f32(Hix2MoeAdaptiveSkipArgs args) {
    if (args.mode == 0u || args.m_tokens == 0u || args.top_k == 0u || args.top_k > 32u) return;
    if (args.eids_va == 0ull || args.wts_va == 0ull) return;
    const uint32_t wave_in_blk = static_cast<uint32_t>(threadIdx.x) >> 5;
    const uint32_t tok = static_cast<uint32_t>(blockIdx.x) * 2u + wave_in_blk;
    if (tok >= args.m_tokens) return;

    G_PTR(uint32_t) eids_row = reinterpret_cast<G_PTR(uint32_t)>(args.eids_va) +
                               static_cast<uint64_t>(tok) * args.top_k;
    G_PTR(float) wts_row = reinterpret_cast<G_PTR(float)>(args.wts_va) +
                           static_cast<uint64_t>(tok) * args.top_k;
    G_PTR(uint32_t) mask_out = (args.skip_mask_va != 0ull)
        ? (reinterpret_cast<G_PTR(uint32_t)>(args.skip_mask_va) + tok)
        : nullptr;

    hix2_kir::moe_adaptive_skip_wave32(
        eids_row,
        wts_row,
        mask_out,
        args.top_k,
        args.min_active,
        args.mode,
        args.base_top_p,
        args.min_top_p,
        args.entropy_gamma);
}
