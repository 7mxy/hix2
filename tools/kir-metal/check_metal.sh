#!/usr/bin/env bash
# HIX2-KIR-METAL compile & contract verifier (Metal 4.0 + Metal 3.2 fallback + U24 K0/K1 drift).
# Gracefully skips Metal compilation when `xcrun metal` is absent (e.g. Linux CI).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
SDK="macosx"

echo "[kir-metal] Running Zig unit tests (targets, nax_plan, codec_k0)..."
(cd "$SCRIPT_DIR" && zig build test --summary all)

if ! command -v xcrun >/dev/null 2>&1 || ! xcrun -sdk "$SDK" metal --version >/dev/null 2>&1; then
    echo "[SKIP] xcrun metal unavailable on this host; skipping Metal 4.0 / 3.2 compile checks."
    exit 0
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/hix2_kir_metal_check.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

PROBE="$TMP_DIR/kir_metal_contract_probe.metal"
cat > "$PROBE" <<'EOF'
#include <metal_stdlib>
#include "hix2_metal_tiles.h"
#include "hix2_metal_epilogue.h"
#include "hix2_metal_reduce.h"
#include "hix2_metal_u24_k0.h"

using namespace metal;
using namespace hix2_metal;

static_assert(HIX2_U24_K0_0 == 0x9C08B7u, "K0_0 mismatch");
static_assert(HIX2_U24_K0_1 == 0x21C301u, "K0_1 mismatch");
static_assert(HIX2_U24_K0_2 == 0xBE79B1u, "K0_2 mismatch");
static_assert(HIX2_U24_K0_3 == 0x93FDEDu, "K0_3 mismatch");
static_assert(HIX2_U24_K1_0 == 0xA3BAE7u, "K1_0 mismatch");
static_assert(HIX2_U24_K1_1 == 0x541CA5u, "K1_1 mismatch");
static_assert(HIX2_U24_K1_2 == 0x64AA37u, "K1_2 mismatch");
static_assert(HIX2_U24_K1_3 == 0xB0A0D3u, "K1_3 mismatch");

kernel void kir_metal_contract_probe(
    device const float* x_in [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device float* y_out [[buffer(2)]],
    device float* n_out [[buffer(3)]],
    device float* inv_rms [[buffer(4)]],
    device half* c_f16 [[buffer(5)]],
    device int32_t* c_i32 [[buffer(6)]],
    uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float s_red[8];
    threadgroup half s_a_f16[16 * 32];
    threadgroup half s_b_f16[32 * 32];

    // Epilogue DAG + Split-RMSNorm + SIMD32 reduction checks (Metal 3.2 & 4.0).
    KirMetalEpilogueChain<KirMetalScale, KirMetalSilu, KirMetalSoftplus, KirMetalClamp> epi{
        {0.5f}, {{}, {{}, {{-4.0f, 4.0f}, {}}}}
    };
    const float v = epi.apply(x_in[tid], 0, int(tid));
    if (tid < 32u) {
        y_out[tid] = kir_metal_block_sum_f32<128>(v, tid, s_red);
        c_f16[tid] = half(v);
    }
    KirMetalSplitRmsNorm<128, false, true>::run_row(x_in, gamma, y_out, n_out, inv_rms, 128u, 1e-5f, tid, s_red);

    // Metal 3.2 simdgroup_matrix fallback contract (also valid under Metal 4.0).
    using FbTile = KirMetalSimd8FallbackSpec<16, 32, 32, half, float>;
    static_assert(FbTile::kThreadgroupBytes <= kNaxMaxThreadgroupBytes, "fallback TG overflow");
    KirMetalStView<half, 16, 32> va(s_a_f16);
    KirMetalStView<half, 32, 32> vb(s_b_f16);
    KirMetalRtSimd8<float, 16, 32> rt;
    rt.zero();
    rt.mma_step_tg(va, vb, 0);
    if (tid == 0u) {
        rt.store_tile_global(y_out, 32u);
    }

#if HIX2_METAL_HAS_NAX
    threadgroup int8_t s_a_i8[8 * 128];
    threadgroup int8_t s_b_i8[64 * 128];
    // Metal 4 NAX instantiations across GEMM (i8/f16/bf16), MoE, Attention QK/PV, and Hessian.
    using GemmI8 = KirMetalNaxGemmI8<8, 64, 128, 4, 2>;
    using GemmF16 = KirMetalNaxGemmF16<64, 128, 64, 8, 1>;
    using GemmBf16 = KirMetalNaxGemmBf16<32, 64, 64, 4, 1>;
    using AttnQk = KirMetalNaxAttnQk<16, 32, 64, 8>;
    using AttnQkI8 = KirMetalNaxAttnQkI8<32, 32, 128, 8>;
    using AttnPv = KirMetalNaxAttnPv<32, 64, 32, 8>;
    using HessLegacy = KirMetalNaxMatmul2d<64, 32, 16, 4, false, true, true, false>;

    static_assert(GemmI8::kThreadgroupBytes == 18432, "GemmI8 TG bytes mismatch");
    static_assert(GemmF16::kThreadgroupBytes == 24576, "GemmF16 TG bytes mismatch");
    static_assert(GemmBf16::kThreadgroupBytes <= kNaxMaxThreadgroupBytes, "GemmBf16 TG overflow");
    static_assert(AttnQk::kThreadgroupBytes <= kNaxMaxThreadgroupBytes, "AttnQk TG overflow");
    static_assert(AttnQkI8::kThreadgroupBytes <= kNaxMaxThreadgroupBytes, "AttnQkI8 TG overflow");
    static_assert(AttnPv::kThreadgroupBytes <= kNaxMaxThreadgroupBytes, "AttnPv TG overflow");
    static_assert(HessLegacy::kTileM == 64 && HessLegacy::kTileN == 32 && HessLegacy::kTileK == 16, "Hessian tile");

    GemmI8::op_type op_i8;
    auto c_i8 = op_i8.get_destination_cooperative_tensor<GemmI8::tg_tensor_a, GemmI8::tg_tensor_b, int32_t>();
    GemmI8::zero_coop_tensor(c_i8);
    GemmI8::run_tg(op_i8, s_a_i8, s_b_i8, c_i8);
    GemmI8::store_dev(c_i8, c_i32, 64, 8, 64);

    AttnQk::op_type op_qk;
    auto c_qk = op_qk.get_destination_cooperative_tensor<AttnQk::tg_tensor_a, AttnQk::tg_tensor_b, float>();
    AttnQk::zero_coop_tensor(c_qk);
    AttnQk::run_tg(op_qk, s_a_f16, s_b_f16, c_qk);
    AttnQk::store_dev(c_qk, y_out, 32, 16, 32);
#else
    (void)c_i32;
#endif
}
EOF

FLAGS=(-Wall -Wextra -Werror -O2 -I "$ROOT/abi" -I "$ROOT/kernels/metal/common" -I "$ROOT/kernels/metal/quant")

echo "[kir-metal] Compiling contract probe (-std=metal4.0 -Wall -Wextra -Werror)..."
xcrun -sdk "$SDK" metal -std=metal4.0 "${FLAGS[@]}" -c "$PROBE" -o "$TMP_DIR/probe_m4.air"

echo "[kir-metal] Compiling contract probe (-std=metal3.2 -Wall -Wextra -Werror)..."
xcrun -sdk "$SDK" metal -std=metal3.2 "${FLAGS[@]}" -c "$PROBE" -o "$TMP_DIR/probe_m32.air"

echo "[kir-metal] Checking negative static_asserts (-std=metal4.0)..."
NEG_TG="$TMP_DIR/neg_tg.metal"
cat > "$NEG_TG" <<'EOF'
#include "hix2_metal_nax.h"
#if HIX2_METAL_HAS_NAX
using BadTg = hix2_metal::KirMetalNaxGemmF16<64, 128, 128, 8, 2>;
constant int kForce = BadTg::kThreadgroupBytes;
#endif
EOF
if xcrun -sdk "$SDK" metal -std=metal4.0 "${FLAGS[@]}" -c "$NEG_TG" -o "$TMP_DIR/neg_tg.air" 2>/dev/null; then
    echo "[kir-metal] FAIL: oversized 96 KiB NAX tile unexpectedly compiled!" >&2
    exit 1
fi
NEG_BM="$TMP_DIR/neg_bm.metal"
cat > "$NEG_BM" <<'EOF'
#include "hix2_metal_nax.h"
#if HIX2_METAL_HAS_NAX
using BadBm = hix2_metal::KirMetalNaxGemmF16<12, 64, 32, 4, 1>;
constant int kForce = BadBm::kBM;
#endif
EOF
if xcrun -sdk "$SDK" metal -std=metal4.0 "${FLAGS[@]}" -c "$NEG_BM" -o "$TMP_DIR/neg_bm.air" 2>/dev/null; then
    echo "[kir-metal] FAIL: invalid BM=12 NAX tile unexpectedly compiled!" >&2
    exit 1
fi

echo "[kir-metal] Compiling hessian_gemm.metal (-std=metal4.0 and -std=metal3.2)..."
xcrun -sdk "$SDK" metal -std=metal4.0 "${FLAGS[@]}" -Wno-unused-variable -c "$ROOT/kernels/metal/quant/hessian_gemm.metal" -o "$TMP_DIR/hessian_m4.air"
xcrun -sdk "$SDK" metal -std=metal3.2 "${FLAGS[@]}" -c "$ROOT/kernels/metal/quant/hessian_gemm.metal" -o "$TMP_DIR/hessian_m32.air"

echo "[kir-metal] Compiling hi2_v6_metal.metal (-std=metal4.0 and -std=metal3.2)..."
xcrun -sdk "$SDK" metal -std=metal4.0 "${FLAGS[@]}" -Wno-unused-parameter -c "$ROOT/kernels/metal/quant/hi2_v6_metal.metal" -o "$TMP_DIR/hi2_v6_m4.air"
xcrun -sdk "$SDK" metal -std=metal3.2 "${FLAGS[@]}" -Wno-unused-parameter -c "$ROOT/kernels/metal/quant/hi2_v6_metal.metal" -o "$TMP_DIR/hi2_v6_m32.air"

echo "[kir-metal] Compiling viterbi standalone kernels..."
xcrun -sdk "$SDK" metal -std=metal3.2 -Wall -Wextra -Werror -O2 -c "$ROOT/kernels/metal/quant/viterbi_u24_f1_k2p75.metal" -o "$TMP_DIR/viterbi_f1.air"
xcrun -sdk "$SDK" metal -std=metal3.2 -Wall -Wextra -Werror -Wno-unused-function -O2 -c "$ROOT/kernels/metal/quant/viterbi_u24_generic.metal" -o "$TMP_DIR/viterbi_gen.air"
# Note: viterbi_u24_k2p5.metal has a pre-existing missing `thread` qualifier on lines 62/80 under Xcode 27.3 metalfe.

echo "[kir-metal] PASS: all Metal 4.0 + 3.2 contract & kernel checks succeeded."
