#include "hix2_kir_glp.h"

extern "C" {

__global__ __launch_bounds__(256, 16)
void hix2_kir_glp_add_f16(Hix2GlpArgs args) {
    hix2_kir_glp_add_impl<HIX2_GLP_DTYPE_F16>(args);
}

__global__ __launch_bounds__(256, 16)
void hix2_kir_glp_add_f32(Hix2GlpArgs args) {
    hix2_kir_glp_add_impl<HIX2_GLP_DTYPE_F32>(args);
}

__global__ __launch_bounds__(256, 16)
void hix2_kir_glp_add_bf16(Hix2GlpArgs args) {
    hix2_kir_glp_add_impl<HIX2_GLP_DTYPE_BF16>(args);
}

__global__ __launch_bounds__(256, 16)
void hix2_kir_glp_project_f16(Hix2GlpArgs args) {
    hix2_kir_glp_project_impl<HIX2_GLP_DTYPE_F16>(args);
}

__global__ __launch_bounds__(256, 16)
void hix2_kir_glp_project_f32(Hix2GlpArgs args) {
    hix2_kir_glp_project_impl<HIX2_GLP_DTYPE_F32>(args);
}

__global__ __launch_bounds__(256, 16)
void hix2_kir_glp_project_bf16(Hix2GlpArgs args) {
    hix2_kir_glp_project_impl<HIX2_GLP_DTYPE_BF16>(args);
}

__global__ __launch_bounds__(256, 4)
void hix2_kir_glp_basis_f16(Hix2GlpV5Args args) {
    hix2_kir_glp_basis_impl<HIX2_GLP_DTYPE_F16>(args);
}

__global__ __launch_bounds__(256, 4)
void hix2_kir_glp_basis_f32(Hix2GlpV5Args args) {
    hix2_kir_glp_basis_impl<HIX2_GLP_DTYPE_F32>(args);
}

__global__ __launch_bounds__(256, 4)
void hix2_kir_glp_basis_bf16(Hix2GlpV5Args args) {
    hix2_kir_glp_basis_impl<HIX2_GLP_DTYPE_BF16>(args);
}

__global__ __launch_bounds__(256, 4)
void hix2_kir_act_prog_f16(Hix2ActProgArgs args) {
    hix2_kir_act_prog_impl<HIX2_GLP_DTYPE_F16>(args);
}

__global__ __launch_bounds__(256, 4)
void hix2_kir_act_prog_f32(Hix2ActProgArgs args) {
    hix2_kir_act_prog_impl<HIX2_GLP_DTYPE_F32>(args);
}

__global__ __launch_bounds__(256, 4)
void hix2_kir_act_prog_bf16(Hix2ActProgArgs args) {
    hix2_kir_act_prog_impl<HIX2_GLP_DTYPE_BF16>(args);
}

} // extern "C"
