#include "hix2_kir_mall.h"
#include "hix2_rdna.h"
#include <stdint.h>

struct Hix2HwProbeArgs {
    uint64_t out_va;   // uint64_t[8]: diagnostic/timing results
    uint64_t buf_a_va; // input/node buffer (64B-aligned BVH node or read slab)
    uint64_t buf_b_va; // atomic/store target VA (peer BAR, host pinned, or uncached VRAM)
    uint32_t iters;
    uint32_t mode;
};

typedef float hix2_f32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t hix2_u32x4 __attribute__((ext_vector_type(4)));

// Probe 1: Ray Accelerator BVH4 box-intersection hardware unit (`image_bvh_intersect_ray`).
// RDNA1 lacks `bvh-insts`; RDNA2 (`gfx103x`) & RDNA3 (`gfx11xx`) expose `image_bvh64_intersect_ray`.
extern "C" __global__ __launch_bounds__(64)
void hix2_probe_bvh4(Hix2HwProbeArgs args) {
    if (blockIdx.x != 0u || threadIdx.x != 0u || args.out_va == 0ull) return;
    G_PTR(uint64_t) out = reinterpret_cast<G_PTR(uint64_t)>(args.out_va);

#if defined(HIX2_RDNA2) || defined(HIX2_RDNA3)
    if (args.buf_a_va == 0ull) {
        out[0] = 0xDEAD0001ull;
        out[1] = 0ull;
        out[2] = 0ull;
        out[3] = 0ull;
        return;
    }
    const uint32_t n_iters = (args.iters > 0u) ? args.iters : 1u;
    const hix2_u32x4 tex_desc = {
        static_cast<uint32_t>(args.buf_a_va),
        static_cast<uint32_t>(args.buf_a_va >> 32),
        0xFFFFFFFFu,
        0x00020000u,
    };
    const uint64_t node_ptr = (args.buf_a_va >> 8) | static_cast<uint64_t>(args.mode & 7u);
    hix2_f32x4 origin = {0.0f, 0.0f, -2.0f, 0.0f};
    const hix2_f32x4 dir = {0.0f, 0.0f, 1.0f, 0.0f};
    const hix2_f32x4 inv_dir = {1.0e6f, 1.0e6f, 1.0f, 0.0f};

    uint64_t acc = 0ull;
    const uint64_t t0 = gpu_wall_clock64();
    for (uint32_t i = 0u; i < n_iters; ++i) {
        origin[0] = static_cast<float>(i & 7u) * 0.01f;
        const hix2_u32x4 res = __builtin_amdgcn_image_bvh_intersect_ray_l(
            node_ptr, 100.0f, origin, dir, inv_dir, tex_desc);
        acc ^= static_cast<uint64_t>(res[0]) | (static_cast<uint64_t>(res[1]) << 32);
    }
    const uint64_t t1 = gpu_wall_clock64();

    out[0] = 0x42564834ull; // "BVH4" OK sentinel
    out[1] = t1 - t0;
    out[2] = acc;
    out[3] = static_cast<uint64_t>(n_iters);
#else
    out[0] = 0xDEAD1011ull; // BVH4 instructions absent on RDNA1
    out[1] = 0ull;
    out[2] = 0ull;
    out[3] = 0ull;
#endif
}

// Probe 2: HW wave/SE/CU hardware register + LDS atomic baseline (GDS/GWS absent on RDNA3).
extern "C" __global__ __launch_bounds__(64)
void hix2_probe_gds_gws(Hix2HwProbeArgs args) {
    if (args.out_va == 0ull) return;
    G_PTR(uint64_t) out = reinterpret_cast<G_PTR(uint64_t)>(args.out_va);

#if defined(HIX2_RDNA3)
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        out[0] = 0xDEAD1100ull; // GDS/GWS hardware removed in RDNA3 (gfx11xx)
        out[1] = 0ull;
        out[2] = 0ull;
        out[3] = 0ull;
    }
#else
    __shared__ uint32_t s_lds[64];
    const uint32_t tid = threadIdx.x;
    s_lds[tid] = 0u;
    __syncthreads();

    uint32_t hw_id = 0u;
    asm volatile("s_getreg_b32 %0, hwreg(4, 0, 32)" : "=s"(hw_id));

    const uint32_t n_iters = (args.iters > 0u) ? args.iters : 1u;
    const uint64_t t0 = gpu_wall_clock64();
    uint32_t sum = 0u;
    for (uint32_t i = 0u; i < n_iters; ++i) {
        sum += atomicAdd(&s_lds[tid & 31u], 1u);
    }
    __syncthreads();
    const uint64_t t1 = gpu_wall_clock64();

    if (blockIdx.x == 0u && tid == 0u) {
        out[0] = 0x47445331ull; // "GDS1" probe completed cleanly
        out[1] = t1 - t0;
        out[2] = static_cast<uint64_t>(hw_id);
        out[3] = static_cast<uint64_t>(sum);
    }
#endif
}

// Probe 3: Cached (slc=0) vs Streaming (slc=1) TA/TD/GL2/MALL read probe.
extern "C" __global__ __launch_bounds__(64)
void hix2_probe_tmu_dcc(Hix2HwProbeArgs args) {
    if (args.out_va == 0ull || args.buf_a_va == 0ull) return;
    G_PTR(uint64_t) out = reinterpret_cast<G_PTR(uint64_t)>(args.out_va);
    G_CPTR(hix2_u32x4) src = reinterpret_cast<G_CPTR(hix2_u32x4)>(args.buf_a_va);

    const uint32_t tid = threadIdx.x;
    const uint32_t n_iters = (args.iters > 0u) ? args.iters : 16u;
    uint32_t acc0 = 0u;
    uint32_t acc1 = 0u;

    const uint64_t t0 = gpu_wall_clock64();
    for (uint32_t it = 0u; it < n_iters; ++it) {
        const uint32_t idx = ((it * 64u + tid) & 255u);
        const hix2_u32x4 v = src[idx];
        acc0 ^= v[0] ^ v[1] ^ v[2] ^ v[3];
    }
    const uint64_t t1 = gpu_wall_clock64();

    for (uint32_t it = 0u; it < n_iters; ++it) {
        const uint32_t idx = ((it * 64u + tid) & 255u);
        const hix2_u32x4 v = __builtin_nontemporal_load(&src[idx]);
        acc1 ^= v[0] ^ v[1] ^ v[2] ^ v[3];
    }
    const uint64_t t2 = gpu_wall_clock64();

    if (blockIdx.x == 0u && tid == 0u) {
        out[0] = t1 - t0;
        out[1] = t2 - t1;
        out[2] = static_cast<uint64_t>(acc0 ^ acc1);
        out[3] = 0x544D5531ull; // "TMU1"
    }
}

// Probe 4: System-scope global atomic + glc store latency probe (PCIe BAR / pinned sysmem / uncached VRAM).
extern "C" __global__ __launch_bounds__(64)
void hix2_probe_pcie_bar_atomic(Hix2HwProbeArgs args) {
    if (blockIdx.x != 0u || threadIdx.x != 0u || args.out_va == 0ull || args.buf_b_va == 0ull) return;
    G_PTR(uint64_t) out = reinterpret_cast<G_PTR(uint64_t)>(args.out_va);
    G_PTR(uint32_t) target = reinterpret_cast<G_PTR(uint32_t)>(args.buf_b_va);

    const uint32_t n_iters = (args.iters > 0u) ? args.iters : 1u;
    uint32_t first_old = 0u;
    uint32_t last_old = 0u;

    const uint64_t t0 = gpu_wall_clock64();
    for (uint32_t i = 0u; i < n_iters; ++i) {
        const uint32_t prev = __atomic_fetch_add(target, 1u, __ATOMIC_RELAXED);
        if (i == 0u) first_old = prev;
        last_old = prev;
    }
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    const uint64_t t1 = gpu_wall_clock64();

    G_PTR(uint32_t) st_ptr = target + 1u;
    for (uint32_t i = 0u; i < n_iters; ++i) {
        const uint32_t val = i + 1u;
#if defined(HIX2_RDNA1) || defined(HIX2_RDNA2)
        asm volatile(
            "global_store_dword %0, %1, off glc\n\t"
            "s_waitcnt_vscnt null, 0"
            :: "v"(st_ptr), "v"(val) : "memory");
#elif defined(HIX2_RDNA3)
        asm volatile(
            "global_store_b32 %0, %1, off glc\n\t"
            "s_waitcnt_vscnt null, 0"
            :: "v"(st_ptr), "v"(val) : "memory");
#else
        *st_ptr = val;
#endif
    }
    const uint64_t t2 = gpu_wall_clock64();

    out[0] = t1 - t0;
    out[1] = t2 - t1;
    out[2] = static_cast<uint64_t>(first_old);
    out[3] = static_cast<uint64_t>(last_old);
}

// Probe 5: Canonical hix2_kir_mall.h SLC/DLC/GLC load, NT store & Wave32 register-budget probe.
extern "C" __global__ KIR_LAUNCH_BOUNDS_W32(64, 4)
void hix2_probe_mall_policy(Hix2HwProbeArgs args) {
    if (blockIdx.x != 0u || threadIdx.x != 0u ||
        args.out_va == 0ull || args.buf_a_va == 0ull || args.buf_b_va == 0ull) return;
    static_assert(KIR_ARCH_MAX_VGPRS == 128 || KIR_ARCH_MAX_VGPRS == 144, "unexpected KIR_ARCH_MAX_VGPRS");
    static_assert(KIR_ARCH_VGPR_GRAN == 16 || KIR_ARCH_VGPR_GRAN == 24, "unexpected KIR_ARCH_VGPR_GRAN");

    G_PTR(uint64_t) out = reinterpret_cast<G_PTR(uint64_t)>(args.out_va);
    G_CPTR(uint32_t) src32 = reinterpret_cast<G_CPTR(uint32_t)>(args.buf_a_va);
    G_CPTR(hix2_kir::kir_u32x2) src2 = reinterpret_cast<G_CPTR(hix2_kir::kir_u32x2)>(args.buf_a_va + 16ull);
    G_CPTR(hix2_kir::kir_u32x4) src4 = reinterpret_cast<G_CPTR(hix2_kir::kir_u32x4)>(args.buf_a_va + 32ull);
    G_PTR(uint32_t) dst32 = reinterpret_cast<G_PTR(uint32_t)>(args.buf_b_va);

    const uint32_t v1 = hix2_kir::kir_load_u32_slc(src32);
    const hix2_kir::kir_u32x2 v2 = hix2_kir::kir_load_u32x2_slc(src2);
    const hix2_kir::kir_u32x4 v4 = hix2_kir::kir_load_u32x4_slc(src4);
    const uint32_t vd = hix2_kir::kir_load_u32_dlc(src32 + 12u);
    const uint32_t vg = hix2_kir::kir_load_u32_glc(src32 + 13u);

    const uint32_t acc = v1 ^ v2[0] ^ v2[1] ^ v4[0] ^ v4[1] ^ v4[2] ^ v4[3] ^ vd ^ vg;
    hix2_kir::kir_store_u32_nt(dst32, acc);

    out[0] = 0x4D414C4Cull; // "MALL" OK sentinel
    out[1] = static_cast<uint64_t>(acc);
    out[2] = static_cast<uint64_t>(KIR_ARCH_MAX_VGPRS);
    out[3] = static_cast<uint64_t>(KIR_ARCH_VGPR_GRAN);
}
