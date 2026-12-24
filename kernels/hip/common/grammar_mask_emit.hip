// HIX2-KIR Fused In-Place GPU Vocabulary Bitmask Kernel Emissions (RDNA1/2/3).
#include "hix2_kir_grammar_mask.h"

extern "C" __global__ __launch_bounds__(hix2_kir::kGrammarMaskBlockThreads)
void hix2_grammar_mask_f32(Hix2GrammarMaskArgs args) {
    // IEEE-754 float -INFINITY bit pattern (0xFF800000u).
    hix2_kir::grammar_mask_apply_inplace<uint32_t, 0xFF800000u>(args);
}

extern "C" __global__ __launch_bounds__(hix2_kir::kGrammarMaskBlockThreads)
void hix2_grammar_mask_f16(Hix2GrammarMaskArgs args) {
    // IEEE-754 half -INFINITY bit pattern (0xFC00u).
    hix2_kir::grammar_mask_apply_inplace<uint16_t, static_cast<uint16_t>(0xFC00u)>(args);
}
