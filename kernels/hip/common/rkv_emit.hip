// HIX2-KIR Unified Rotated KV-Cache (HI2-KV) round-trip kernel emission (RDNA1/2/3).
#include "hix2_kir_rkv.h"

extern "C" __global__ __launch_bounds__(hix2_kir::kRkvThreads)
void hix2_rkv_encode_roundtrip_f32(Hix2RkvRoundtripArgs args) {
    hix2_kir::rkv_encode_roundtrip_body(args);
}
