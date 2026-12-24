#pragma once
// HIX2-KIR Fused In-Place GPU Vocabulary Bitmask Header (RDNA1/2/3).
//
// Masks disallowed tokens to -inf directly in FP32/FP16 logits inside a captured
// AQL graph with zero host logit D2H sync. When mask_enabled == 0 or
// bitmask_va == 0, every wave exits immediately (zero-cost unconstrained path).
//
// Mapping: 256 threads/CTA (8 Wave32s), 1 Wave32 per 32-token bitmask word:
//   - Scalar-broadcast word load (1 x 4 B per 32 tokens)
//   - Uniform fast-skip when word == 0xFFFFFFFFu (zero HBM writes)
//   - Coalesced 128 B (FP32) / 64 B (FP16) writes on masked words
//   - Strictly address_space(1) global pointers (zero flat_* ops)

#include "hix2_arch_spec.h"
#include "hix2_common.h"
#include "hix2_rdna.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Must match src/server/grammar_mask.zig and kernels/metal/common/grammar_mask_metal.metal.
struct Hix2GrammarMaskArgs {
    uint64_t logits_va;
    uint64_t bitmask_va;
    uint32_t m_rows;
    uint32_t vocab_size;
    uint32_t logits_stride;
    uint32_t mask_stride_u32;
    uint32_t mask_enabled;
    uint32_t pad;
}; // 40 bytes

#ifdef __cplusplus
}

static_assert(sizeof(Hix2GrammarMaskArgs) == 40, "Hix2GrammarMaskArgs size mismatch");
#endif

namespace hix2_kir {

static_assert(kTargetArch.wave_size == 32, "grammar mask requires Wave32 target");

inline constexpr uint32_t kGrammarMaskBlockThreads = 256u;
inline constexpr uint32_t kGrammarMaskWavesPerCta = kGrammarMaskBlockThreads / 32u;

template <typename ElemT, ElemT NegInfBits>
__device__ __forceinline__ void grammar_mask_apply_inplace(const Hix2GrammarMaskArgs& args) {
    if (args.mask_enabled == 0u ||
        args.bitmask_va == 0ull ||
        args.logits_va == 0ull ||
        args.vocab_size == 0u) {
        return;
    }

    const uint32_t row = hix2_readfirst_u32(static_cast<uint32_t>(blockIdx.y));
    if (row >= args.m_rows) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = hix2_readfirst_u32(tid >> 5);
    const uint32_t lane = tid & 31u;
    const uint32_t n_words = hix2_readfirst_u32((args.vocab_size + 31u) >> 5);
    const uint32_t start_w = hix2_readfirst_u32(
        static_cast<uint32_t>(blockIdx.x) * kGrammarMaskWavesPerCta + wave);
    const uint32_t step_w = hix2_readfirst_u32(
        static_cast<uint32_t>(gridDim.x) * kGrammarMaskWavesPerCta);

    G_CPTR(uint32_t) mask_row = reinterpret_cast<G_CPTR(uint32_t)>(args.bitmask_va) +
        static_cast<uint64_t>(row) * static_cast<uint64_t>(args.mask_stride_u32);
    G_PTR(ElemT) logits_row = reinterpret_cast<G_PTR(ElemT)>(args.logits_va) +
        static_cast<uint64_t>(row) * static_cast<uint64_t>(args.logits_stride);

    for (uint32_t w_idx = start_w; w_idx < n_words; w_idx += step_w) {
        const uint32_t word = hix2_readfirst_u32(mask_row[w_idx]);
        if (word == 0xFFFFFFFFu) continue;
        const uint32_t tok = (w_idx << 5) + lane;
        if (tok < args.vocab_size && (word == 0u || ((word >> lane) & 1u) == 0u)) {
            logits_row[tok] = NegInfBits;
        }
    }
}

} // namespace hix2_kir
