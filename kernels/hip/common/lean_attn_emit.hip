// HIX2-KIR Wave32 Single-Launch Stream-K LeanAttention Kernel Emissions (RDNA1/2/3).
// Exports GQA (128/256) and MLA (576/512) decode kernels in FP16 and int8_per32 KV.
#include "hix2_kir_lean_attn.h"

extern "C" __global__ __launch_bounds__(hix2_kir::kLeanAttnBlockThreads)
void hix2_lean_attn_gqa128_fp16(Hix2LeanAttnArgs args) {
    hix2_kir::lean_attn_streamk_body<128, 128, false, false>(args);
}

extern "C" __global__ __launch_bounds__(hix2_kir::kLeanAttnBlockThreads)
void hix2_lean_attn_gqa128_i8(Hix2LeanAttnArgs args) {
    hix2_kir::lean_attn_streamk_body<128, 128, true, false>(args);
}

extern "C" __global__ __launch_bounds__(hix2_kir::kLeanAttnBlockThreads)
void hix2_lean_attn_gqa256_fp16(Hix2LeanAttnArgs args) {
    hix2_kir::lean_attn_streamk_body<256, 256, false, false>(args);
}

extern "C" __global__ __launch_bounds__(hix2_kir::kLeanAttnBlockThreads)
void hix2_lean_attn_gqa256_i8(Hix2LeanAttnArgs args) {
    hix2_kir::lean_attn_streamk_body<256, 256, true, false>(args);
}

extern "C" __global__ __launch_bounds__(hix2_kir::kLeanAttnBlockThreads)
void hix2_lean_attn_mla576_fp16(Hix2LeanAttnArgs args) {
    hix2_kir::lean_attn_streamk_body<576, 512, false, true>(args);
}

extern "C" __global__ __launch_bounds__(hix2_kir::kLeanAttnBlockThreads)
void hix2_lean_attn_mla576_i8(Hix2LeanAttnArgs args) {
    hix2_kir::lean_attn_streamk_body<576, 512, true, true>(args);
}
