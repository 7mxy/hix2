// HIX2-KIR-METAL: u24_tri_f1_k2p75_d4 (cid 5) top-64 tail-biting Viterbi.
// One 256-thread threadgroup per 16x16 tile. Scalar compute, not NAX.
// Layout: KS=7 coarse bits/step, 1 fine bit per weight (delta=4), 22 words/tile
// (14 MSB-first coarse words + 8 byte-lane LSB-first fine words).
#include <metal_stdlib>
using namespace metal;

#ifndef KIR_KS
#define KIR_KS 7u
#endif
#ifndef KIR_NW
#define KIR_NW 22u
#endif
constant uint KS = KIR_KS;
constant uint NW = KIR_NW;
constant uint FB = 1u;
constant uint DELTA = 4u;
constant uint BEAM = 64u;
constant uint CAND = 256u;
constant uint BRANCH_N = 1u << KS;
constant uint QUARTER_N = BRANCH_N / 4u;
constant uint WC = (64u * KS + 31u) / 32u;
constant uint STATE_MASK = (1u << (24u - KS)) - 1u;
constant uint K0[4] = {0x9C08B7u, 0x21C301u, 0xBE79B1u, 0x93FDEDu};

// Evaluate one 4-weight step with per-weight fine-bit selection. Each lane's
// fine bit only affects this step, so minimizing over fw=0/1 per lane gives the
// exact branch cost. q (optional) receives the chosen weights; fw_out (optional)
// receives the 4-bit mask of chosen fine bits.
static inline float eval_step(uint win, uint k0, threadgroup const float* y,
                              threadgroup int8_t* q, uint lane,
                              threadgroup uchar* fw_out) {
    uint a = (win & 0xFFFFFFu) * k0;
    uint hi = (a >> 4) & 0x0F0F0F0Fu;
    uint lo = a & 0x0F0F0F0Fu;
    const int bias = (int)(DELTA * ((1u << FB) - 1u));
    const int step = (int)(2u * DELTA);
    float err = 0.0f;
    uint fw = 0u;
    for (uint v = 0u; v < 4u; v++) {
        int hv = (int)((hi >> (8u * v)) & 0x0Fu);
        int lv = (int)((lo >> (8u * v)) & 0x0Fu);
        int base = hv - lv - bias;
        int t0 = max(-127, min(127, base));
        int t1 = max(-127, min(127, base + step));
        float d0 = (float)t0 - y[v];
        float d1 = (float)t1 - y[v];
        float e0 = d0 * d0;
        float e1 = d1 * d1;
        int tot = t0;
        if (e1 < e0) {
            tot = t1;
            err += e1;
            fw |= 1u << v;
        } else {
            err += e0;
        }
        if (q != nullptr) {
            q[lane * 4u + v] = (int8_t)tot;
        }
    }
    if (fw_out != nullptr) {
        *fw_out = (uchar)fw;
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

kernel void kir_metal_viterbi_u24_f1_k2p75(
    device const float* src [[buffer(0)]],
    device int8_t* qout [[buffer(1)]],
    device uint* words [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]])
{
    threadgroup float s_y[64 * 4];
    threadgroup int8_t s_q[64 * 4];
    threadgroup float s_cost[64];
    threadgroup uint s_state[64];
    threadgroup uint64_t s_key[CAND];
    threadgroup uint s_meta[CAND];
    threadgroup uchar s_prev[64 * 64];
    threadgroup ushort s_br[64 * 64];
    threadgroup ushort s_win[64];
    threadgroup uchar s_fw[64];
    threadgroup uint s_s0;

    const uint tile = gid;
    s_y[tid] = src[tile * 256u + tid];
    if (tid == 0u) s_s0 = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 2u; pass++) {
        if (tid < BEAM) {
            s_cost[tid] = (tid == 0u) ? 0.0f : as_type<float>(0x7F800000u);
            s_state[tid] = s_s0;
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
                for (uint branch = tid; branch < BRANCH_N; branch += 256u) {
                    if ((branch & req_mask) != req_val) continue;
                    uint win = ((s_s0 & STATE_MASK) << KS) | branch;
                    uint st = win & STATE_MASK;
                    float cost = eval_step(win, K0[t & 3u], s_y + t * 4u, nullptr, 0u, nullptr);
                    if (cost < best) { best = cost; best_state = st; best_meta = meta_pack(0u, branch); }
                }
            } else {
                uint prev = tid >> 2;
                uint quarter = tid & 3u;
                if (s_cost[prev] < as_type<float>(0x7F800000u)) {
                    uint ps = s_state[prev];
                    float pc = s_cost[prev];
                    uint base_branch = quarter * QUARTER_N;
                    for (uint b = 0u; b < QUARTER_N; b++) {
                        uint branch = base_branch + b;
                        if ((branch & req_mask) != req_val) continue;
                        uint win = (ps << KS) | branch;
                        uint st = win & STATE_MASK;
                        float cost = pc + eval_step(win, K0[t & 3u], s_y + t * 4u, nullptr, 0u, nullptr);
                        if (cost < best) { best = cost; best_state = st; best_meta = meta_pack(prev, branch); }
                    }
                }
            }
            s_key[tid] = key_make(best_state, best);
            s_meta[tid] = best_meta;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            bitonic(s_key, s_meta, tid);
            if (tid > 0u && key_state(s_key[tid]) == key_state(s_key[tid - 1u])) {
                s_key[tid] = key_make(key_state(s_key[tid]), as_type<float>(0x7F800000u));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bitonic_cost(s_key, s_meta, tid);

            if (tid < BEAM) {
                s_state[tid] = key_state(s_key[tid]);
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
        (void)eval_step(win, K0[tid & 3u], s_y + tid * 4u, s_q, tid, s_fw + tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        for (uint v = 0u; v < 4u; v++) {
            qout[tile * 256u + tid * 4u + v] = s_q[tid * 4u + v];
        }
    }

    if (tid < WC) {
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
    } else if (tid < NW) {
        uint f = tid - WC;
        uint fw_word = 0u;
        for (uint j = 0u; j < 8u; j++) {
            uint m = (uint)s_fw[f * 8u + j];
            for (uint v = 0u; v < 4u; v++) {
                fw_word |= ((m >> v) & 1u) << (8u * v + j);
            }
        }
        words[tile * NW + tid] = fw_word;
    }
}
