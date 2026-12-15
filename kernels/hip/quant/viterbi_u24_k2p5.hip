// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR-HIP: u24_tri_k2p5 tail-biting Viterbi encoder (V620 / gfx1030).
//
// Plain AMDGCN/HIP-source kernel: no ROCm/HIP runtime headers and no runtime
// API calls. Compiled offline to a standalone HSACO loaded through hix2's
// direct KFD/AQL loader.
//
// Layout matches kernels/metal/quant/viterbi_u24_k2p5.metal:
//   src:   contiguous F32 [num_tiles * 256], one 16x16 tile per workgroup.
//   qout:  contiguous signed 8-bit [num_tiles * 256], clipped to [-127, 127].
//   words: contiguous u32 [num_tiles * 20]; 20 u32 words = 640 bits =
//          64 steps * 10 bits, MSB-first within each 32-bit word.
//   One 256-thread workgroup per tile (top-64 beam, 4 branches per beam slot,
//   256 candidates per step; two passes: forward + tail-biting constraint).
// Constants K0 and bit packing match kernels/metal/quant/viterbi_u24_k2p5.metal.

struct KirHipViterbiU24K2p5Args {
    unsigned long long src_va;
    unsigned long long qout_va;
    unsigned long long words_va;
    unsigned int num_tiles;
    unsigned int pad;
};
static_assert(sizeof(KirHipViterbiU24K2p5Args) == 32, "KirHipViterbiU24K2p5Args must be 32 bytes");

#if defined(__HIP_DEVICE_COMPILE__)
#define KIR_GLOBAL_PTR(T) T __attribute__((address_space(1))) *
#define KIR_GLOBAL_CPTR(T) const T __attribute__((address_space(1))) *
#else
#define KIR_GLOBAL_PTR(T) T*
#define KIR_GLOBAL_CPTR(T) const T*
#endif

static constexpr unsigned int KIR_U24_KS = 10u;
static constexpr unsigned int KIR_U24_NW = 20u;
static constexpr unsigned int KIR_U24_BEAM = 64u;
static constexpr unsigned int KIR_U24_CAND = 256u;
static constexpr unsigned int KIR_U24_STEPS = 64u;
static constexpr unsigned int KIR_U24_STATE_MASK = (1u << 14) - 1u;

__device__ __forceinline__ unsigned int kir_u24_k0(unsigned int phase) {
    switch (phase & 3u) {
    case 0u: return 0x9C08B7u;
    case 1u: return 0x21C301u;
    case 2u: return 0xBE79B1u;
    default: return 0x93FDEDu;
    }
}

__device__ __forceinline__ float kir_pos_inf() {
    return __builtin_bit_cast(float, 0x7F800000u);
}

__device__ __forceinline__ unsigned long long kir_key_make(unsigned int state, float cost) {
    return (static_cast<unsigned long long>(state) << 32) |
        static_cast<unsigned long long>(__builtin_bit_cast(unsigned int, cost));
}

__device__ __forceinline__ unsigned int kir_key_state(unsigned long long key) {
    return static_cast<unsigned int>(key >> 32) & 0xFFFFu;
}

__device__ __forceinline__ float kir_key_cost(unsigned long long key) {
    return __builtin_bit_cast(float, static_cast<unsigned int>(key));
}

__device__ __forceinline__ unsigned int kir_meta_pack(unsigned int prev, unsigned int branch) {
    return (prev & 0x7Fu) | ((branch & 0x3FFu) << 7);
}

__device__ __forceinline__ unsigned int kir_meta_prev(unsigned int meta) {
    return meta & 0x7Fu;
}

__device__ __forceinline__ unsigned int kir_meta_branch(unsigned int meta) {
    return (meta >> 7) & 0x3FFu;
}

__device__ __forceinline__ float kir_eval_step(
    unsigned int win,
    unsigned int k0,
    const float* y,
    signed char* q,
    unsigned int lane) {
    const unsigned int a = (win & 0xFFFFFFu) * k0;
    const unsigned int hi = (a >> 4) & 0x0F0F0F0Fu;
    const unsigned int lo = a & 0x0F0F0F0Fu;
    const unsigned int qs = ((hi | 0x80808080u) - lo) ^ 0x80808080u;
    float err = 0.0f;
#pragma unroll
    for (unsigned int v = 0u; v < 4u; ++v) {
        const int c = static_cast<int>(static_cast<signed char>((qs >> (8u * v)) & 0xFFu));
        const int tot = c > 127 ? 127 : (c < -127 ? -127 : c);
        if (q != nullptr) {
            q[lane * 4u + v] = static_cast<signed char>(tot);
        }
        const float d = static_cast<float>(tot) - y[v];
        err += d * d;
    }
    return err;
}

__device__ __forceinline__ void kir_bitonic(
    unsigned long long* key,
    unsigned int* meta,
    unsigned int tid) {
    for (unsigned int k = 2u; k <= KIR_U24_CAND; k <<= 1) {
        for (unsigned int j = k >> 1; j > 0u; j >>= 1) {
            const unsigned int i = tid ^ j;
            if (i > tid) {
                const bool up = ((tid & k) == 0u);
                const bool gt = key[tid] > key[i];
                if (gt == up) {
                    const unsigned long long tk = key[tid];
                    key[tid] = key[i];
                    key[i] = tk;
                    const unsigned int tm = meta[tid];
                    meta[tid] = meta[i];
                    meta[i] = tm;
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void kir_bitonic_cost(
    unsigned long long* key,
    unsigned int* meta,
    unsigned int tid) {
    for (unsigned int k = 2u; k <= KIR_U24_CAND; k <<= 1) {
        for (unsigned int j = k >> 1; j > 0u; j >>= 1) {
            const unsigned int i = tid ^ j;
            if (i > tid) {
                const bool up = ((tid & k) == 0u);
                const bool gt = kir_key_cost(key[tid]) > kir_key_cost(key[i]);
                if (gt == up) {
                    const unsigned long long tk = key[tid];
                    key[tid] = key[i];
                    key[i] = tk;
                    const unsigned int tm = meta[tid];
                    meta[tid] = meta[i];
                    meta[i] = tm;
                }
            }
            __syncthreads();
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void kir_hip_viterbi_u24_k2p5(KirHipViterbiU24K2p5Args args) {
    const unsigned int tile = static_cast<unsigned int>(blockIdx.x);
    if (tile >= args.num_tiles) {
        return;
    }
    const unsigned int tid = static_cast<unsigned int>(threadIdx.x);

    __shared__ __attribute__((aligned(16))) float s_y[KIR_U24_BEAM * 4u];
    __shared__ __attribute__((aligned(16))) signed char s_q[KIR_U24_BEAM * 4u];
    __shared__ __attribute__((aligned(16))) float s_cost[KIR_U24_BEAM];
    __shared__ __attribute__((aligned(16))) unsigned short s_state[KIR_U24_BEAM];
    __shared__ __attribute__((aligned(16))) unsigned long long s_key[KIR_U24_CAND];
    __shared__ __attribute__((aligned(16))) unsigned int s_meta[KIR_U24_CAND];
    __shared__ __attribute__((aligned(16))) unsigned char s_prev[KIR_U24_STEPS * KIR_U24_BEAM];
    __shared__ __attribute__((aligned(16))) unsigned short s_br[KIR_U24_STEPS * KIR_U24_BEAM];
    __shared__ __attribute__((aligned(16))) unsigned short s_win[KIR_U24_STEPS];
    __shared__ unsigned int s_s0;

    KIR_GLOBAL_CPTR(float) src = reinterpret_cast<KIR_GLOBAL_CPTR(float)>(args.src_va);
    KIR_GLOBAL_PTR(signed char) qout = reinterpret_cast<KIR_GLOBAL_PTR(signed char)>(args.qout_va);
    KIR_GLOBAL_PTR(unsigned int) words = reinterpret_cast<KIR_GLOBAL_PTR(unsigned int)>(args.words_va);

    s_y[tid] = src[tile * 256u + tid];
    if (tid == 0u) {
        s_s0 = 0u;
    }
    __syncthreads();

    for (unsigned int pass = 0u; pass < 2u; ++pass) {
        if (tid < KIR_U24_BEAM) {
            s_cost[tid] = (tid == 0u) ? 0.0f : kir_pos_inf();
            s_state[tid] = static_cast<unsigned short>(s_s0);
        }
        __syncthreads();

        for (unsigned int t = 0u; t < KIR_U24_STEPS; ++t) {
            unsigned int req_mask = 0u;
            unsigned int req_val = 0u;
            if (pass == 1u) {
                for (unsigned int b = 0u; b < KIR_U24_KS; ++b) {
                    const unsigned int pos = t * KIR_U24_KS + b;
                    if (pos >= KIR_U24_STEPS * KIR_U24_KS - (24u - KIR_U24_KS)) {
                        const unsigned int s0_bit = KIR_U24_STEPS * KIR_U24_KS - 1u - pos;
                        const unsigned int bbit = 1u << (KIR_U24_KS - 1u - b);
                        req_mask |= bbit;
                        if (s_s0 & (1u << s0_bit)) {
                            req_val |= bbit;
                        }
                    }
                }
            }

            float best = kir_pos_inf();
            unsigned int best_state = 0u;
            unsigned int best_meta = 0u;

            if (t == 0u) {
                for (unsigned int k = 0u; k < 4u; ++k) {
                    const unsigned int branch = (k << 8) | tid;
                    if ((branch & req_mask) != req_val) {
                        continue;
                    }
                    const unsigned int win = ((s_s0 & KIR_U24_STATE_MASK) << KIR_U24_KS) | branch;
                    const unsigned int st = win & KIR_U24_STATE_MASK;
                    const float cost = kir_eval_step(win, kir_u24_k0(t & 3u), s_y + t * 4u, nullptr, 0u);
                    if (cost < best) {
                        best = cost;
                        best_state = st;
                        best_meta = kir_meta_pack(0u, branch);
                    }
                }
            } else {
                const unsigned int prev = tid >> 2;
                const unsigned int quarter = tid & 3u;
                if (s_cost[prev] < kir_pos_inf()) {
                    const unsigned int ps = static_cast<unsigned int>(s_state[prev]) & KIR_U24_STATE_MASK;
                    const float pc = s_cost[prev];
                    for (unsigned int b = 0u; b < 256u; ++b) {
                        const unsigned int branch = quarter * 256u + b;
                        if ((branch & req_mask) != req_val) {
                            continue;
                        }
                        const unsigned int win = (ps << KIR_U24_KS) | branch;
                        const unsigned int st = win & KIR_U24_STATE_MASK;
                        const float cost = pc + kir_eval_step(win, kir_u24_k0(t & 3u), s_y + t * 4u, nullptr, 0u);
                        if (cost < best) {
                            best = cost;
                            best_state = st;
                            best_meta = kir_meta_pack(prev, branch);
                        }
                    }
                }
            }

            s_key[tid] = kir_key_make(best_state, best);
            s_meta[tid] = best_meta;
            __syncthreads();

            kir_bitonic(s_key, s_meta, tid);

            if (tid > 0u && kir_key_state(s_key[tid]) == kir_key_state(s_key[tid - 1u])) {
                const unsigned int st = kir_key_state(s_key[tid]);
                s_key[tid] = kir_key_make(st, kir_pos_inf());
            }
            __syncthreads();

            kir_bitonic_cost(s_key, s_meta, tid);

            if (tid < KIR_U24_BEAM) {
                s_state[tid] = static_cast<unsigned short>(kir_key_state(s_key[tid]));
                s_cost[tid] = kir_key_cost(s_key[tid]);
                if (pass == 1u) {
                    s_prev[t * KIR_U24_BEAM + tid] = static_cast<unsigned char>(kir_meta_prev(s_meta[tid]));
                    s_br[t * KIR_U24_BEAM + tid] = static_cast<unsigned short>(kir_meta_branch(s_meta[tid]));
                }
            }
            __syncthreads();
        }

        if (pass == 0u && tid == 0u) {
            s_s0 = static_cast<unsigned int>(s_state[0]);
        }
        __syncthreads();
    }

    if (tid == 0u) {
        unsigned int cur = 0u;
        for (int t = static_cast<int>(KIR_U24_STEPS) - 1; t >= 0; --t) {
            const unsigned int ut = static_cast<unsigned int>(t);
            s_win[ut] = s_br[ut * KIR_U24_BEAM + cur];
            cur = static_cast<unsigned int>(s_prev[ut * KIR_U24_BEAM + cur]);
        }
    }
    __syncthreads();

    if (tid < KIR_U24_BEAM) {
        unsigned int win = 0u;
        for (int k = 3; k >= 0; --k) {
            const unsigned int st = (tid + 64u - static_cast<unsigned int>(k)) & 63u;
            win = (win << KIR_U24_KS) | static_cast<unsigned int>(s_win[st]);
        }
        win &= 0xFFFFFFu;
        (void)kir_eval_step(win, kir_u24_k0(tid & 3u), s_y + tid * 4u, s_q, tid);
    }
    __syncthreads();

    if (tid < KIR_U24_BEAM) {
        for (unsigned int v = 0u; v < 4u; ++v) {
            qout[tile * 256u + tid * 4u + v] = s_q[tid * 4u + v];
        }
    }

    if (tid < KIR_U24_NW) {
        unsigned int cw = 0u;
        for (unsigned int bit = 0u; bit < 32u; ++bit) {
            const unsigned int pos = tid * 32u + bit;
            if (pos >= KIR_U24_STEPS * KIR_U24_KS) {
                break;
            }
            const unsigned int st = pos / KIR_U24_KS;
            const unsigned int j = pos % KIR_U24_KS;
            const unsigned int b = (static_cast<unsigned int>(s_win[st]) >> (KIR_U24_KS - 1u - j)) & 1u;
            cw |= b << (31u - bit);
        }
        words[tile * KIR_U24_NW + tid] = cw;
    }
}
