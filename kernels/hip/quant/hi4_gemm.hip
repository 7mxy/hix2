// HIX2-KIR HI4 v0 kernels (gfx1030: v_dot8_i32_i4).
//
// ABI symbols:
//   hix2_hi4_gemm        W4A4 GEMM, 32 tokens x (4*8) rows per block
//   hix2_hi4_prep_sums   sumq[r,g] = sum of the 32 int4 codes of the group
//   hix2_hi4_act_quant   signed-Hadamard-128 + per-token/group asym int4 pack
//
// Reference: v62-study/docs/specs/hi4-v0.md §3-§7.

#include "hix2_hi4_codec.h"
#include "hix2_kir_quant.h"
#include "hix2_rdna.h"

namespace {

__device__ __forceinline__ float hi4_rint(float v) {
    return rintf(v);
}

__device__ __forceinline__ int hi4_clamp_i4(int q) {
    return q < -8 ? -8 : (q > 7 ? 7 : q);
}

// pack four int4 codes (nibbles 0..3, little-endian)
__device__ __forceinline__ unsigned int hi4_pack4(int q0, int q1, int q2, int q3) {
    return (static_cast<unsigned int>(q0) & 0xFu) |
           ((static_cast<unsigned int>(q1) & 0xFu) << 4) |
           ((static_cast<unsigned int>(q2) & 0xFu) << 8) |
           ((static_cast<unsigned int>(q3) & 0xFu) << 12);
}

} // namespace

extern "C" __global__ __launch_bounds__(256, 4)
void hix2_hi4_gemm(const hix2_kir::KirHi4GemmArgs p) {
    hix2_kir::kir_hi4_gemm_run<8, 4>(p);
}

// One thread per (row, group): sum the 32 sign-extended int4 codes.
extern "C" __global__ __launch_bounds__(256)
void hix2_hi4_prep_sums(const hix2_kir::Hix2Hi4PrepSumsArgs p) {
    const uint32_t idx = static_cast<uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint32_t groups = p.k_cols >> 5;
    if (idx >= p.n_rows * groups) return;
    const uint32_t r = idx / groups;
    const uint32_t g = idx - r * groups;
    G_CPTR(unsigned int) wq = reinterpret_cast<G_CPTR(unsigned int)>(p.wq_va);
    G_PTR(int) sumq = reinterpret_cast<G_PTR(int)>(p.sumq_va);
    const uint64_t base = static_cast<uint64_t>(r) * (p.k_cols >> 3) + 4u * g;
    int s = hix2_kir::hi4_word_sum(wq[base + 0]);
    s += hix2_kir::hi4_word_sum(wq[base + 1]);
    s += hix2_kir::hi4_word_sum(wq[base + 2]);
    s += hix2_kir::hi4_word_sum(wq[base + 3]);
    sumq[static_cast<uint64_t>(r) * groups + g] = s;
}

// One warp per (token, 128-column block):
//   signed Hadamard-128 (natural order, 1/sqrt(128)) -> 4 x 32 asym int4 groups.
extern "C" __global__ __launch_bounds__(32)
void hix2_hi4_act_quant(const hix2_kir::Hix2Hi4ActQuantArgs p) {
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    const uint32_t blk = static_cast<uint32_t>(blockIdx.x);
    if (m >= p.m_tokens || blk >= p.n_blocks) return;

    G_CPTR(uint16_t) x = reinterpret_cast<G_CPTR(uint16_t)>(p.x_va);
    G_CPTR(signed char) signs = reinterpret_cast<G_CPTR(signed char)>(p.signs_va);
    G_PTR(unsigned int) aq = reinterpret_cast<G_PTR(unsigned int)>(p.aq_va);
    G_PTR(float) sa = reinterpret_cast<G_PTR(float)>(p.sa_va);
    G_PTR(int) zp = reinterpret_cast<G_PTR(int)>(p.zp_va);

    // Four consecutive elements per lane: block*128 + lane*4 + j.
    const uint64_t x_base = static_cast<uint64_t>(m) * p.k_cols + blk * 128u + lane * 4u;
    const uint64_t s_base = static_cast<uint64_t>(blk) * 128u + lane * 4u;
    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float value = hix2_h_bits2f(x[x_base + static_cast<uint64_t>(j)]);
        if (p.signs_va != 0ull) {
            value *= (signs[s_base + static_cast<uint64_t>(j)] < 0) ? -1.0f : 1.0f;
        }
        v[j] = value;
    }

    // Intra-lane stages: stride 1 then 2.
    {
        const float a = v[0] + v[1], b = v[0] - v[1];
        const float c = v[2] + v[3], d = v[2] - v[3];
        v[0] = a; v[1] = b; v[2] = c; v[3] = d;
    }
    {
        const float a = v[0] + v[2], b = v[1] + v[3];
        const float c = v[0] - v[2], d = v[1] - v[3];
        v[0] = a; v[1] = b; v[2] = c; v[3] = d;
    }
    // Cross-lane stages: element stride 4*2^s <=> lane xor (1<<s).
    #pragma unroll
    for (int s = 0; s < 5; ++s) {
        const uint32_t mask = 1u << s;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float pv = __shfl_xor(v[j], mask);
            v[j] = (lane & mask) ? (pv - v[j]) : (v[j] + pv);
        }
    }
    const float inv_sqrt128 = 0.08838834764831845f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= inv_sqrt128;

    // Group of 32 = 8 lanes x 4 values; 4 groups per 128-block.
    const uint32_t gl = lane & 7u;      // lane within group (word index)
    const uint32_t g = lane >> 3;       // group within block (0..3)
    float lo = v[0], hi = v[0];
    #pragma unroll
    for (int j = 1; j < 4; ++j) {
        lo = v[j] < lo ? v[j] : lo;
        hi = v[j] > hi ? v[j] : hi;
    }
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        const uint32_t mask = 1u << s;
        lo = fminf(lo, __shfl_xor(lo, mask));
        hi = fmaxf(hi, __shfl_xor(hi, mask));
    }
    float s_scale = (hi - lo) / 15.0f;
    if (!(s_scale > 0.0f)) s_scale = 1e-6f;
    // Center zero-point: q in [-8,7] with sa = (max-min)/15 spans [min,max].
    // A min-anchored zp (draft spec) saturates everything above min+7*sa.
    const int z = static_cast<int>(hi4_rint(0.5f * (hi + lo)));
    const int q0 = hi4_clamp_i4(static_cast<int>(hi4_rint((v[0] - static_cast<float>(z)) / s_scale)));
    const int q1 = hi4_clamp_i4(static_cast<int>(hi4_rint((v[1] - static_cast<float>(z)) / s_scale)));
    const int q2 = hi4_clamp_i4(static_cast<int>(hi4_rint((v[2] - static_cast<float>(z)) / s_scale)));
    const int q3 = hi4_clamp_i4(static_cast<int>(hi4_rint((v[3] - static_cast<float>(z)) / s_scale)));

    // Pair adjacent lanes: each word carries 8 codes (spec §5), so the even
    // lane of the pair writes its own four plus its partner's four.
    const int q0p = __shfl_xor(q0, 1);
    const int q1p = __shfl_xor(q1, 1);
    const int q2p = __shfl_xor(q2, 1);
    const int q3p = __shfl_xor(q3, 1);
    if ((gl & 1u) == 0u) {
        const uint64_t word_index = static_cast<uint64_t>(m) * (p.k_cols >> 3) +
                                    static_cast<uint64_t>(blk) * 32u + g * 4u + (gl >> 1);
        aq[word_index] = hi4_pack4(q0, q1, q2, q3) |
                         (hi4_pack4(q0p, q1p, q2p, q3p) << 16);
    }
    if (gl == 0u) {
        const uint64_t gi = static_cast<uint64_t>(m) * (p.k_cols >> 5) +
                            static_cast<uint64_t>(blk) * 4u + g;
        sa[gi] = s_scale;
        zp[gi] = z;
    }
}
