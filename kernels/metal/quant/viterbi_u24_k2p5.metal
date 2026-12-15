// HIX2-KIR-METAL: u24_tri k=10 top-64 tail-biting Viterbi.
// One 256-thread threadgroup per 16x16 tile. Scalar compute, not NAX.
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
constant uint BEAM = 64u;
constant uint CAND = 256u;
constant uint STATE_MASK = (1u << (24u - KS)) - 1u;
constant uint K0[4] = {0x9C08B7u, 0x21C301u, 0xBE79B1u, 0x93FDEDu};

static inline float eval_step(uint win, uint k0, threadgroup const float* y, threadgroup int8_t* q, uint lane) {
    uint a = (win & 0xFFFFFFu) * k0;
    uint hi = (a >> 4) & 0x0F0F0F0Fu;
    uint lo = a & 0x0F0F0F0Fu;
    uint qs = ((hi | 0x80808080u) - lo) ^ 0x80808080u;
    float err = 0.0f;
    for (uint v = 0; v < 4u; v++) {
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
static inline ushort key_state(uint64_t key) { return (ushort)(key >> 32); }
static inline float key_cost(uint64_t key) { return as_type<float>((uint)key); }
static inline uint64_t key_make(uint state, float cost) { return ((uint64_t)state << 32) | (uint)as_type<uint>(cost); }
static inline ushort key_state_at(uint64_t key) { return (ushort)(key >> 32); }

static void bitonic(threadgroup uint64_t* key, threadgroup uint* meta, uint tid) {
    for (uint k = 2u; k <= CAND; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            uint i = tid ^ j;
            if (i > tid) {
                bool up = ((tid & k) == 0u);
                bool gt = key[tid] > key[i];
                if (gt == up) {
                    uint64_t tk = key[tid]; key[tid] = key[i]; key[i] = tk;
                    uint tm = meta[tid]; meta[tid] = meta[i]; meta[i] = tm;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

static void bitonic_cost(threadgroup uint64_t* key, threadgroup uint* meta, uint tid) {
    for (uint k = 2u; k <= CAND; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            uint i = tid ^ j;
            if (i > tid) {
                bool up = ((tid & k) == 0u);
                bool gt = key_cost(key[tid]) > key_cost(key[i]);
                if (gt == up) {
                    uint64_t tk = key[tid]; key[tid] = key[i]; key[i] = tk;
                    uint tm = meta[tid]; meta[tid] = meta[i]; meta[i] = tm;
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
    threadgroup int8_t s_q[64 * 4];
    threadgroup float s_cost[64];
    threadgroup ushort s_state[64];
    threadgroup uint64_t s_key[CAND];
    threadgroup uint s_meta[CAND];
    threadgroup uchar s_prev[64 * 64];
    threadgroup ushort s_br[64 * 64];
    threadgroup ushort s_win[64];
    threadgroup uint s_s0;

    const uint tile = gid;
    s_y[tid] = src[tile * 256u + tid];
    if (tid == 0u) s_s0 = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 2u; pass++) {
        if (tid < BEAM) {
            s_cost[tid] = (tid == 0u) ? 0.0f : as_type<float>(0x7F800000u);
            s_state[tid] = (ushort)s_s0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = 0u; t < 64u; t++) {
            uint req_mask = 0u, req_val = 0u;
            if (pass == 1u) {
                for (uint b = 0u; b < KS; b++) {
                    uint pos = t * KS + b;
                    if (pos >= 64u * KS - (24u - KS)) {
                        uint s0_bit = 64u * KS - 1u - pos;
                        uint bbit = 1u << (KS - 1u - b);
                        req_mask |= bbit;
                        if (s_s0 & (1u << s0_bit)) req_val |= bbit;
                    }
                }
            }

            float best = as_type<float>(0x7F800000u);
            uint best_state = 0u, best_meta = 0u;
            if (t == 0u) {
                const uint reps = (1u << KS) / 256u;
                for (uint k = 0u; k < reps; k++) {
                    uint branch = (k << 8) | tid;
                    if ((branch & req_mask) != req_val) continue;
                    uint win = ((s_s0 & STATE_MASK) << KS) | branch;
                    uint st = win & STATE_MASK;
                    float cost = eval_step(win, K0[t & 3u], s_y + t * 4u, nullptr, 0u);
                    if (cost < best) { best = cost; best_state = st; best_meta = meta_pack(0u, branch); }
                }
            } else {
                uint prev = tid >> 2;
                uint quarter = tid & 3u;
                if (s_cost[prev] < as_type<float>(0x7F800000u)) {
                    uint ps = s_state[prev];
                    float pc = s_cost[prev];
                    const uint span = (1u << KS) / 4u;
                    for (uint b = 0u; b < span; b++) {
                        uint branch = quarter * span + b;
                        if ((branch & req_mask) != req_val) continue;
                        uint win = (ps << KS) | branch;
                        uint st = win & STATE_MASK;
                        float cost = pc + eval_step(win, K0[t & 3u], s_y + t * 4u, nullptr, 0u);
                        if (cost < best) { best = cost; best_state = st; best_meta = meta_pack(prev, branch); }
                    }
                }
            }
            s_key[tid] = key_make(best_state, best);
            s_meta[tid] = best_meta;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            bitonic(s_key, s_meta, tid);
            if (tid > 0u && key_state_at(s_key[tid]) == key_state_at(s_key[tid - 1u])) {
                s_key[tid] = key_make(key_state_at(s_key[tid]), as_type<float>(0x7F800000u));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bitonic_cost(s_key, s_meta, tid);

            if (tid < BEAM) {
                s_state[tid] = key_state_at(s_key[tid]);
                s_cost[tid] = key_cost(s_key[tid]);
                if (pass == 1u) {
                    s_prev[t * 64u + tid] = (uchar)meta_prev(s_meta[tid]);
                    s_br[t * 64u + tid] = (ushort)meta_branch(s_meta[tid]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (pass == 0u && tid == 0u) s_s0 = s_state[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        uint cur = 0u;
        for (int t = 63; t >= 0; t--) {
            s_win[t] = s_br[(uint)t * 64u + cur];
            cur = s_prev[(uint)t * 64u + cur];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        uint win = 0u;
        for (int k = 3; k >= 0; k--) {
            uint st = (tid + 64u - (uint)k) & 63u;
            win = (win << KS) | (uint)s_win[st];
        }
        win &= 0xFFFFFFu;
        (void)eval_step(win, K0[tid & 3u], s_y + tid * 4u, s_q, tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0u; i < 256u; i += 256u) {
        if (tid < 64u) {
            for (uint v = 0u; v < 4u; v++) qout[tile * 256u + tid * 4u + v] = s_q[tid * 4u + v];
        }
    }

    if (tid < NW) {
        uint cw = 0u;
        for (uint bit = 0u; bit < 32u; bit++) {
            uint pos = tid * 32u + bit;
            if (pos >= 64u * KS) break;
            uint st = pos / KS;
            uint j = pos % KS;
            uint b = ((uint)s_win[st] >> (KS - 1u - j)) & 1u;
            cw |= b << (31u - bit);
        }
        words[tile * NW + tid] = cw;
    }
}
