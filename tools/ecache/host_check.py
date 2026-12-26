#!/usr/bin/env python3
"""CPU check of the HIX2_DS41_EXPERT_CACHE kernels (hix2_ds41_ecache_setup/_copy).

Extracts the two kernels (and the descriptor rebase helper) from dsv41_moe.hip, compiles them
for the host with single-thread shims (blockDim = 1, so every tid-strided loop covers all
work), and runs a randomized decode simulation against a reference LRU model. After every step
it checks that EVERY expert's live descriptor points at bytes equal to that expert's weights
(resident, cached, scratch-staged or GTT), that hits/installs/overflow match the model, and
that an expert listed in several groups (small-m grouping) is cached once.
Usage: python3 -I tools/ecache/host_check.py [steps] [seed] [cache_slots] [scratch_slots]"""
import os, re, subprocess, sys, tempfile

root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
src = open(os.path.join(root, "kernels/hip/deepseek41/dsv41_moe.hip")).read()
a = src.index("__device__ __forceinline__ void ds41_stage_rebase_desc")
b = src.index("extern \"C\" __global__", a)
rebase = src[a:b]
c = src.index("/* ---- Persistent decode expert cache")
d = src.index("void hix2_ds41_ecache_copy")
d = src.index("\n}\n", d) + 3
kern = src[c:d]

shim = r'''
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(x)
#define __shared__ static
#define G_PTR(T) T*
#define G_CPTR(T) const T*
struct Dim3 { uint32_t x, y, z; };
static Dim3 threadIdx{0,0,0}, blockIdx{0,0,0}, blockDim{1,1,1}, gridDim{1,1,1};
static inline uint32_t atomicAdd(uint32_t* p, uint32_t v) { uint32_t o = *p; *p += v; return o; }
static inline void __threadfence() {}
static inline void __syncthreads() {}
struct uint4 { uint32_t x, y, z, w; };
#include "abi/common/hix2_quant_abi.h"
#include "abi/deepseek41/hix2_deepseek41_abi.h"
'''

main = r'''
static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint32_t rnd() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t)rng; }

int main(int argc, char** argv) {
    const int steps = argc > 1 ? atoi(argv[1]) : 4000;
    rng ^= argc > 2 ? strtoull(argv[2], nullptr, 10) * 0x2545F4914F6CDD1Dull : 0;
    const uint32_t E = 96, RES = 40, STRIDE = 1024;
    const uint32_t NC = argc > 3 ? (uint32_t)atoi(argv[3]) : 12, NS = argc > 4 ? (uint32_t)atoi(argv[4]) : 4;
    const uint32_t one_tbl = (uint32_t)(((E * sizeof(Hix2Hi2V6Desc)) + 255) / 256 * 256);
    std::vector<uint8_t> weights(E * STRIDE), vram(RES * STRIDE), cache(NC * STRIDE), scratch(NS * STRIDE);
    for (auto& w : weights) w = (uint8_t)rnd();
    std::vector<uint8_t> gtt(E * STRIDE, 0);
    std::vector<Hix2Ds41StageCold> cold(E);
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t len = STRIDE - 16 * (e % 5);
        if (e < RES) { memcpy(&vram[e * STRIDE], &weights[e * STRIDE], STRIDE); cold[e] = {0, 0, 0}; }
        else { memcpy(&gtt[e * STRIDE], &weights[e * STRIDE], STRIDE); cold[e] = {(uint64_t)(uintptr_t)&gtt[e * STRIDE], len, 0}; }
    }
    std::vector<uint8_t> live(3 * one_tbl, 0), bak(3 * one_tbl, 0);
    auto desc = [&](std::vector<uint8_t>& t, uint32_t tb, uint32_t e) { return (Hix2Hi2V6Desc*)&t[tb * one_tbl + e * sizeof(Hix2Hi2V6Desc)]; };
    for (uint32_t t = 0; t < 3; ++t) for (uint32_t e = 0; e < E; ++e) {
        uint8_t* base = e < RES ? &vram[e * STRIDE] : &gtt[e * STRIDE];
        Hix2Hi2V6Desc d; memset(&d, 0, sizeof d);
        d.codes_va = (uint64_t)(uintptr_t)(base + 0x40 * t);
        d.row_scale_va = (uint64_t)(uintptr_t)(base + 0x200 + t);
        *desc(live, t, e) = d; *desc(bak, t, e) = d;
    }
    std::vector<uint32_t> list(4 + NS, 0), cst(8 + 2 * NC, 0), cpy(1 + 3 * (NC + NS), 0);
    for (uint32_t j = 0; j < NC; ++j) cst[8 + j] = 0xffffffffu;
    std::vector<Hix2MoeUniqueGroup> groups(64); uint32_t nu = 0;
    Hix2Ds41ExpertCacheArgs a{};
    a.groups_va = (uint64_t)(uintptr_t)groups.data(); a.num_uniq_va = (uint64_t)(uintptr_t)&nu;
    a.descs_va = (uint64_t)(uintptr_t)live.data(); a.backup_va = (uint64_t)(uintptr_t)bak.data();
    a.cold_va = (uint64_t)(uintptr_t)cold.data(); a.list_va = (uint64_t)(uintptr_t)list.data();
    a.scratch_va = (uint64_t)(uintptr_t)scratch.data(); a.cache_va = (uint64_t)(uintptr_t)cache.data();
    a.cstate_va = (uint64_t)(uintptr_t)cst.data(); a.copy_va = (uint64_t)(uintptr_t)cpy.data();
    a.one_tbl = one_tbl; a.n_experts = E; a.n_scratch = NS; a.slot_stride = STRIDE; a.n_cache = NC;
    /* reference model */
    std::vector<uint32_t> rtag(NC, 0xffffffffu), rlast(NC, 0);
    uint64_t r_hits = 0, r_inst = 0, r_over = 0, r_cold = 0, r_evict = 0;
    int bad = 0, dup_steps = 0;
    for (int s = 1; s <= steps; ++s) {
        /* skewed routing: a drifting hot set plus random tail */
        std::vector<uint32_t> ids; uint32_t want = 1 + rnd() % 30;
        const uint32_t drift = (s / 200) % E;
        while (ids.size() < want) {
            uint32_t e = (rnd() % 3) ? (drift + rnd() % 24) % E : rnd() % E;
            if (std::find(ids.begin(), ids.end(), e) == ids.end()) ids.push_back(e);
        }
        if (s % 97 == 0) ids.push_back(E + 5);  /* out-of-range eid must be ignored */
        /* small-m grouping repeats an expert in several groups (> max_cnt tokens on one expert) */
        if (rnd() % 3 == 0) { const uint32_t k = 1 + rnd() % 3; for (uint32_t i = 0; i < k; ++i) ids.push_back(ids[rnd() % ids.size()]); ++dup_steps; }
        nu = (uint32_t)ids.size();
        for (uint32_t u = 0; u < nu; ++u) { memset(&groups[u], 0, sizeof groups[u]); groups[u].eid = ids[u]; }
        /* reference: hits first, then misses in the same order the kernel collects them */
        const uint32_t clk = s;
        std::vector<uint32_t> miss;
        std::vector<uint32_t> seen;
        for (uint32_t e : ids) {
            if (std::find(seen.begin(), seen.end(), e) != seen.end()) continue;
            seen.push_back(e);
            if (e >= E || e < RES) continue;
            ++r_cold;
            auto it = std::find(rtag.begin(), rtag.end(), e);
            if (it != rtag.end()) { rlast[it - rtag.begin()] = clk; ++r_hits; } else miss.push_back(e);
        }
        uint32_t nscr = 0;
        for (uint32_t e : miss) {
            if (cold[e].len > STRIDE) { ++r_over; continue; }
            int best = -1; uint32_t bl = 0xffffffffu;
            for (uint32_t j = 0; j < NC; ++j) if (rlast[j] != clk && rlast[j] < bl) { best = (int)j; bl = rlast[j]; }
            if (best >= 0) { if (rtag[best] != 0xffffffffu) ++r_evict; rtag[best] = e; rlast[best] = clk; ++r_inst; }
            else if (nscr < NS) ++nscr; else ++r_over;
        }
        /* run kernels */
        hix2_ds41_ecache_setup(a);
        gridDim = {NC + NS, 1, 1};
        for (uint32_t bx = 0; bx < NC + NS; ++bx) { blockIdx = {bx, 0, 0}; hix2_ds41_ecache_copy(a); }
        gridDim = {1, 1, 1}; blockIdx = {0, 0, 0};
        /* every descriptor must point at that expert's bytes */
        for (uint32_t t = 0; t < 3; ++t) for (uint32_t e = 0; e < E; ++e) {
            const Hix2Hi2V6Desc* d = desc(live, t, e);
            const uint8_t* p = (const uint8_t*)(uintptr_t)d->codes_va - 0x40 * t;
            const uint8_t* q = (const uint8_t*)(uintptr_t)d->row_scale_va - 0x200 - t;
            const uint32_t len = e < RES ? STRIDE : cold[e].len;
            if (p != q || memcmp(p, &weights[e * STRIDE], len) != 0) {
                if (bad < 10) fprintf(stderr, "step %d table %u expert %u: descriptor points at wrong bytes\n", s, t, e);
                ++bad;
            }
        }
        if (cst[1] != r_hits || cst[2] != r_inst || cst[3] != r_evict || list[2] != r_cold || list[3] != r_over) {
            if (bad < 10) fprintf(stderr, "step %d counters: hits %u/%llu inst %u/%llu evict %u/%llu cold %u/%llu over %u/%llu\n", s,
                cst[1], (unsigned long long)r_hits, cst[2], (unsigned long long)r_inst, cst[3], (unsigned long long)r_evict,
                list[2], (unsigned long long)r_cold, list[3], (unsigned long long)r_over);
            ++bad;
        }
        for (uint32_t j = 0; j < NC; ++j) if (cst[8 + j] != rtag[j]) { if (bad < 10) fprintf(stderr, "step %d tag mismatch slot %u\n", s, j); ++bad; break; }
        for (uint32_t j = 0; j < NC; ++j) for (uint32_t k = j + 1; k < NC; ++k)
            if (cst[8 + j] != 0xffffffffu && cst[8 + j] == cst[8 + k]) { if (bad < 10) fprintf(stderr, "step %d expert %u cached twice\n", s, cst[8 + j]); ++bad; }
    }
    printf("steps=%d cold_routed=%llu cache_hits=%llu installs=%llu evictions=%llu overflow=%llu hit_rate=%.1f%% dup_steps=%d bad=%d\n", steps,
        (unsigned long long)r_cold, (unsigned long long)r_hits, (unsigned long long)r_inst, (unsigned long long)r_evict,
        (unsigned long long)r_over, r_cold ? 100.0 * r_hits / r_cold : 0.0, dup_steps, bad);
    return bad ? 1 : 0;
}
'''

steps = sys.argv[1] if len(sys.argv) > 1 else "4000"
seed = sys.argv[2] if len(sys.argv) > 2 else "1"
nc = sys.argv[3] if len(sys.argv) > 3 else "12"
ns = sys.argv[4] if len(sys.argv) > 4 else "4"
with tempfile.TemporaryDirectory() as td:
    cpp = os.path.join(td, "ecache_check.cpp")
    open(cpp, "w").write(shim + rebase + kern + main)
    exe = os.path.join(td, "ecache_check")
    subprocess.run(["g++", "-std=c++17", "-O1", "-Wall", "-Wno-unused-variable", "-Wno-unknown-pragmas", "-fsanitize=address,undefined",
                    "-I", root, cpp, "-o", exe], check=True)
    sys.exit(subprocess.run([exe, steps, seed, nc, ns]).returncode)
