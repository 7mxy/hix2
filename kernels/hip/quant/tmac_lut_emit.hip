// HIX2-KIR T-MAC Wave32 Register-LUT GEMV/GEMM Kernels (RDNA1/2/3).
#include "hix2_kir_tmac.h"

extern "C" __global__ __launch_bounds__(128, 4)
void hix2_tmac_gemv_k2(Hix2TmacGemvArgs args) {
    hix2_kir::tmac_gemv_wave32_impl<2u, true>(args);
}

extern "C" __global__ __launch_bounds__(128, 4)
void hix2_tmac_gemv_k3(Hix2TmacGemvArgs args) {
    hix2_kir::tmac_gemv_wave32_impl<3u, true>(args);
}

extern "C" __global__ __launch_bounds__(128, 4)
void hix2_tmac_gemv_k4(Hix2TmacGemvArgs args) {
    hix2_kir::tmac_gemv_wave32_impl<4u, true>(args);
}

extern "C" __global__ __launch_bounds__(128, 4)
void hix2_tmac_gemm_m8(Hix2TmacGemvArgs args) {
    hix2_kir::tmac_gemm_m8_impl<true>(args);
}
