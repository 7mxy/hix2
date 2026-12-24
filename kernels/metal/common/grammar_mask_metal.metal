// HIX2-KIR-METAL: Fused In-Place GPU Vocabulary Bitmask Twin.
// Matches kernels/hip/common/hix2_kir_grammar_mask.h & src/server/grammar_mask.zig ABI.
#include <metal_stdlib>
using namespace metal;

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

static_assert(sizeof(Hix2GrammarMaskArgs) == 40, "Hix2GrammarMaskArgs size mismatch");

constant constexpr uint32_t kGmWavesPerTg = 8u;

template <typename ElemT, ElemT NegInfBits>
static inline void grammar_mask_metal_apply(
    constant Hix2GrammarMaskArgs& args,
    uint3 grid_dim,
    uint3 gid,
    uint3 lid) {
    if (args.mask_enabled == 0u ||
        args.bitmask_va == 0ull ||
        args.logits_va == 0ull ||
        args.vocab_size == 0u) {
        return;
    }

    const uint32_t row = gid.y;
    if (row >= args.m_rows) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_words = (args.vocab_size + 31u) >> 5;
    const uint32_t start_w = gid.x * kGmWavesPerTg + wave;
    const uint32_t step_w = grid_dim.x * kGmWavesPerTg;

    device const uint32_t* mask_row =
        reinterpret_cast<device const uint32_t*>(args.bitmask_va) +
        uint64_t(row) * uint64_t(args.mask_stride_u32);
    device ElemT* logits_row =
        reinterpret_cast<device ElemT*>(args.logits_va) +
        uint64_t(row) * uint64_t(args.logits_stride);

    for (uint32_t w_idx = start_w; w_idx < n_words; w_idx += step_w) {
        const uint32_t word = mask_row[w_idx];
        if (word == 0xFFFFFFFFu) continue;
        const uint32_t tok = (w_idx << 5) + lane;
        if (tok < args.vocab_size && (word == 0u || ((word >> lane) & 1u) == 0u)) {
            logits_row[tok] = NegInfBits;
        }
    }
}

kernel void hix2_grammar_mask_f32(
    constant Hix2GrammarMaskArgs& args [[buffer(0)]],
    uint3 grid_dim [[threadgroups_per_grid]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    grammar_mask_metal_apply<uint32_t, 0xFF800000u>(args, grid_dim, gid, lid);
}

kernel void hix2_grammar_mask_f16(
    constant Hix2GrammarMaskArgs& args [[buffer(0)]],
    uint3 grid_dim [[threadgroups_per_grid]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    grammar_mask_metal_apply<uint16_t, uint16_t(0xFC00u)>(args, grid_dim, gid, lid);
}
