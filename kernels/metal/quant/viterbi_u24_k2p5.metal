// HIX2-KIR-METAL: u24_tri k=10/k=12 top-128 tail-biting Viterbi.
// One 256-thread threadgroup per 16x16 tile. Scalar compute, not NAX.
// Top-128 beam, 512 candidates, matching the CPU reference search.
#include <metal_stdlib>
using namespace metal;

#ifndef KIR_KS
#define KIR_KS 10u
#endif
#ifndef KIR_NW
#define KIR_NW 20u
#endif
constant uint KS = KIR_KS;
constant uint NW = KIR_NW;
constant uint BEAM = 128u;
constant uint CAND = 512u;
constant uint BRANCH_N = 1u << KS;
constant uint HALF_N = BRANCH_N / 2u;
constant uint STATE_MASK = (1u << (24u - KS)) - 1u;
constant uint K0[4] = {0x9C08B7u, 0x21C301u, 0xBE79B1u, 0x93FDEDu};

static inline float eval_step(uint win, uint k0, threadgroup const float* y,
                              device int8_t* q, uint lane) {
    uint a = (win & 0xFFFFFFu) * k0;
    uint hi = (a >> 4) & 0x0F0F0F0Fu;
    uint lo = a & 0x0F0F0F0Fu;
    uint qs = ((hi | 0x80808080u) - lo) ^ 0x80808080u;
    float err = 0.0f;
    for (uint v = 0u; v < 4u; v++) {
        int c = (int)(int8_t)((qs >> (8u * v)) & 0xFFu);
        int tot = max(-127, min(127, c));
        if (q != nullptr) q[lane * 4u + v] = (int8_t)tot;
        float d = (float)tot - y[v];
        err += d * d;
    }
    return err;
}

static inline uint meta_pack(uint prev, uint branch) { return (prev & 0x7Fu) | ((branch & 0xFFFu) << 7); }
static inline uint meta_prev(uint meta) { return meta & 0x7Fu; }
static inline uint meta_branch(uint meta) { return (meta >> 7) & 0xFFFu; }
static inline uint key_state(uint64_t key) { return (uint)(key >> 32); }
static inline float key_cost(uint64_t key) { return as_type<float>((uint)key); }
static inline uint64_t key_make(uint state, float cost) { return ((uint64_t)state << 32) | (uint)as_type<uint>(cost); }

static void bitonic(threadgroup uint64_t* key, threadgroup uint* meta, uint tid) {
    for (uint k = 2u; k <= CAND; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            for (uint h = 0u; h < 2u; h++) {
                const uint idx = tid + h * 256u;
                const uint i = idx ^ j;
                if (i > idx) {
                    const bool up = ((idx & k) == 0u);
                    const bool gt = key[idx] > key[i];
                    if (gt == up) {
                        const uint64_t tk = key[idx];
                        key[idx] = key[i];
                        key[i] = tk;
                        const uint tm = meta[idx];
                        meta[idx] = meta[i];
                        meta[i] = tm;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

static void bitonic_cost(threadgroup uint64_t* key, threadgroup uint* meta, uint tid) {
    for (uint k = 2u; k <= CAND; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            for (uint h = 0u; h < 2u; h++) {
                const uint idx = tid + h * 256u;
                const uint i = idx ^ j;
                if (i > idx) {
                    const bool up = ((idx & k) == 0u);
                    const bool gt = key_cost(key[idx]) > key_cost(key[i]);
                    if (gt == up) {
                        const uint64_t tk = key[idx];
                        key[idx] = key[i];
                        key[i] = tk;
                        const uint tm = meta[idx];
                        meta[idx] = meta[i];
                        meta[i] = tm;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void kir_metal_viterbi_u24_k2p5(
    device const float* src [[buffer(0)]],
    device int8_t* qout [[buffer(1)]],
    device uint* words [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]])
{
    threadgroup float s_y[64 * 4];
    threadgroup uint64_t s_key[CAND];
    threadgroup uint s_meta[CAND];
    threadgroup uchar s_prev[64 * BEAM];
    threadgroup ushort s_br[64 * BEAM];
    threadgroup ushort s_win[64];
    threadgroup uint s_s0;

    const uint tile = gid;
    s_y[tid] = src[tile * 256u + tid];
    if (tid == 0u) s_s0 = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inf = as_type<float>(0x7F800000u);
    for (uint pass = 0u; pass < 2u; pass++) {
        const uint start_state = (pass == 0u) ? 0u : s_s0;
        for (uint t = 0u; t < 64u; t++) {
            uint req_mask = 0u, req_val = 0u;
            if (pass == 1u) {
                const uint m_bits = 24u - KS;
                const uint bc = 64u * KS;
                const uint n_close = (m_bits + KS - 1u) / KS;
                if (t >= 64u - n_close) {
                    for (uint b = 0u; b < KS; b++) {
                        const uint pos = t * KS + b;
                        if (pos >= bc - m_bits) {
                            const uint s0_bit = bc - 1u - pos;
                            const uint bbit = 1u << (KS - 1u - b);
                            req_mask |= bbit;
                            if (start_state & (1u << s0_bit)) req_val |= bbit;
                        }
                    }
                }
            }

            const uint k0 = K0[t & 3u];

            uint64_t cur_key = 0u;
            if (t > 0u) {
                cur_key = s_key[tid >> 1u];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            float c0 = inf, c1 = inf;
            uint st0 = 0xFFFFFFFFu, st1 = 0xFFFFFFFFu;
            uint mt0 = 0u, mt1 = 0u;
            if (t == 0u) {
                const uint reps = BRANCH_N / 256u;
                for (uint k = 0u; k < reps; k++) {
                    const uint branch = (k << 8u) | tid;
                    if ((branch & req_mask) != req_val) continue;
                    const uint win = (((start_state & STATE_MASK) << KS) | branch) & 0xFFFFFFu;
                    const float tot = eval_step(win, k0, s_y + t * 4u, nullptr, 0u);
                    const uint nst = win & STATE_MASK;
                    const uint meta = meta_pack(0u, branch);
                    if (tot < c0) {
                        c1 = c0;
                        st1 = st0;
                        mt1 = mt0;
                        c0 = tot;
                        st0 = nst;
                        mt0 = meta;
                    } else if (tot < c1) {
                        c1 = tot;
                        st1 = nst;
                        mt1 = meta;
                    }
                }
            } else {
                const uint pi = tid >> 1u;
                const uint hsel = tid & 1u;
                const uint ps = key_state(cur_key);
                const float pc = key_cost(cur_key);
                if (pc < 1e29f) {
                    const uint b_start = hsel * HALF_N;
                    for (uint b = 0u; b < HALF_N; b++) {
                        const uint branch = b_start + b;
                        if ((branch & req_mask) != req_val) continue;
                        const uint win = ((ps << KS) | branch) & 0xFFFFFFu;
                        const float tot = pc + eval_step(win, k0, s_y + t * 4u, nullptr, 0u);
                        const uint nst = win & STATE_MASK;
                        const uint meta = meta_pack(pi, branch);
                        if (tot < c0) {
                            c1 = c0;
                            st1 = st0;
                            mt1 = mt0;
                            c0 = tot;
                            st0 = nst;
                            mt0 = meta;
                        } else if (tot < c1) {
                            c1 = tot;
                            st1 = nst;
                            mt1 = meta;
                        }
                    }
                }
            }
            s_key[tid] = key_make(st0, c0);
            s_meta[tid] = mt0;
            s_key[tid + 256u] = key_make(st1, c1);
            s_meta[tid + 256u] = mt1;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            bitonic(s_key, s_meta, tid);

            const uint st_a = key_state(s_key[tid]);
            const uint st_b = key_state(s_key[tid + 256u]);
            bool dup_a = false;
            if (tid > 0u) dup_a = (st_a == key_state(s_key[tid - 1u]));
            const bool dup_b = (st_b == key_state(s_key[tid + 255u]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (dup_a) s_key[tid] = key_make(st_a, inf);
            if (dup_b) s_key[tid + 256u] = key_make(st_b, inf);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            bitonic_cost(s_key, s_meta, tid);

            if (pass == 1u && tid < BEAM) {
                s_prev[t * BEAM + tid] = (uchar)meta_prev(s_meta[tid]);
                s_br[t * BEAM + tid] = (ushort)meta_branch(s_meta[tid]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (pass == 0u && tid == 0u) s_s0 = key_state(s_key[0]) & STATE_MASK;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        uint cur = 0u;
        for (int t = 63; t >= 0; t--) {
            s_win[(uint)t] = s_br[(uint)t * BEAM + cur];
            cur = (uint)s_prev[(uint)t * BEAM + cur];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        uint win = 0u;
        for (int k = 3; k >= 0; k--) {
            const uint st = (tid + 64u - (uint)k) & 63u;
            win = (win << KS) | (uint)s_win[st];
        }
        win &= 0xFFFFFFu;
        (void)eval_step(win, K0[tid & 3u], s_y + tid * 4u, qout + tile * 256u, tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < NW) {
        uint cw = 0u;
        for (uint bit = 0u; bit < 32u; bit++) {
            const uint pos = tid * 32u + bit;
            if (pos >= 64u * KS) break;
            const uint st = pos / KS;
            const uint j = pos % KS;
            const uint b = ((uint)s_win[st] >> (KS - 1u - j)) & 1u;
            cw |= b << (31u - bit);
        }
        words[tile * NW + tid] = cw;
    }
}
