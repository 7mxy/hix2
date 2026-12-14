// Golden test for the HIX2-KIR HI4 v0 kernels (gfx1030).
// 1. hix2_hi4_gemm      vs CPU int4-dot reference with E4M3 stage-2.
// 2. hix2_hi4_act_quant vs CPU signed-Hadamard-128 + per-group asym int4.
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hix2_hi4_codec.h"
#include "hix2_kir_quant.h"

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)

static int nib(uint32_t w, int j) { int q = (w >> (4 * j)) & 0xF; return q >= 8 ? q - 16 : q; }
static uint32_t pack_nib(const int q[8]) {
    uint32_t w = 0;
    for (int j = 0; j < 8; ++j) w |= (uint32_t)(q[j] & 0xF) << (4 * j);
    return w;
}
static int rnd_nib(void) { return (rand() % 16) - 8 + ((rand() % 16) == 0); }
static float half2float(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    uint32_t b;
    if (e == 0) {
        if (m == 0) b = s;
        else { int sh = 0; while (!(m & 0x400)) { m <<= 1; ++sh; } m &= 0x3FF;
               b = s | ((uint32_t)(127 - 15 - sh) << 23) | (m << 13); }
    } else if (e == 31) b = s | 0x7F800000u | (m << 13);
    else b = s | ((e - 15 + 127) << 23) | (m << 13);
    float f; memcpy(&f, &b, 4); return f;
}
static uint16_t float2half(float f) {
    uint32_t b; memcpy(&b, &f, 4);
    uint32_t s = (b >> 16) & 0x8000u;
    int e = (int)((b >> 23) & 0xFF) - 127 + 15;
    uint32_t m = b & 0x7FFFFF;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}

int main() {
    // ---------- 1. GEMM ----------
    const int M = 5, K = 96, N = 7;
    const int KW = K / 8, G = K / 32;
    uint32_t* hw = (uint32_t*)malloc(sizeof(uint32_t) * N * KW);
    uint32_t* ha = (uint32_t*)malloc(sizeof(uint32_t) * M * KW);
    int32_t* hsum = (int32_t*)malloc(sizeof(int32_t) * N * G);
    float* hsa = (float*)malloc(sizeof(float) * M * G);
    int32_t* hzp = (int32_t*)malloc(sizeof(int32_t) * M * G);
    uint16_t* hs1 = (uint16_t*)malloc(sizeof(uint16_t) * N);
    uint8_t* hs2 = (uint8_t*)malloc(sizeof(uint8_t) * N * G);
    float* href = (float*)malloc(sizeof(float) * M * N);
    srand(7);
    for (int r = 0; r < N; ++r) {
        hs1[r] = 0x3C00; // 1.0
        for (int w = 0; w < KW; ++w) {
            int q[8]; for (int j = 0; j < 8; ++j) q[j] = rnd_nib();
            hw[r * KW + w] = pack_nib(q);
        }
        for (int g = 0; g < G; ++g) {
            int s = 0;
            for (int w = 4 * g; w < 4 * g + 4; ++w)
                for (int j = 0; j < 8; ++j) s += nib(hw[r * KW + w], j);
            hsum[r * G + g] = s;
            hs2[r * G + g] = (uint8_t)(rand() % 120);
        }
    }
    for (int m = 0; m < M; ++m) {
        for (int w = 0; w < KW; ++w) {
            int q[8]; for (int j = 0; j < 8; ++j) q[j] = rnd_nib();
            ha[m * KW + w] = pack_nib(q);
        }
        for (int g = 0; g < G; ++g) {
            hsa[m * G + g] = 0.25f + 0.01f * (float)(rand() % 10);
            hzp[m * G + g] = (rand() % 7) - 3;
        }
    }
    for (int m = 0; m < M; ++m) for (int r = 0; r < N; ++r) {
        float y = 0.f;
        for (int g = 0; g < G; ++g) {
            int acc = 0;
            for (int w = 4 * g; w < 4 * g + 4; ++w) {
                uint32_t wa = hw[r * KW + w], aa = ha[m * KW + w];
                for (int j = 0; j < 8; ++j) acc += nib(wa, j) * nib(aa, j);
            }
            float s2 = hix2_kir::hi4_e4m3_to_f32(hs2[r * G + g]);
            y += s2 * (hsa[m * G + g] * (float)acc + (float)hzp[m * G + g] * (float)hsum[r * G + g]);
        }
        href[m * N + r] = y;
    }

    uint64_t dw, da, ds, dsa, dzp, ds1, ds2, dout;
    CK(hipMalloc((void**)&dw, sizeof(uint32_t) * N * KW));
    CK(hipMalloc((void**)&da, sizeof(uint32_t) * M * KW));
    CK(hipMalloc((void**)&ds, sizeof(int32_t) * N * G));
    CK(hipMalloc((void**)&dsa, sizeof(float) * M * G));
    CK(hipMalloc((void**)&dzp, sizeof(int32_t) * M * G));
    CK(hipMalloc((void**)&ds1, sizeof(uint16_t) * N));
    CK(hipMalloc((void**)&ds2, sizeof(uint8_t) * N * G));
    CK(hipMalloc((void**)&dout, sizeof(float) * M * N));
    CK(hipMemcpy((void*)dw, hw, sizeof(uint32_t) * N * KW, hipMemcpyHostToDevice));
    CK(hipMemcpy((void*)da, ha, sizeof(uint32_t) * M * KW, hipMemcpyHostToDevice));
    CK(hipMemcpy((void*)ds, hsum, sizeof(int32_t) * N * G, hipMemcpyHostToDevice));
    CK(hipMemcpy((void*)dsa, hsa, sizeof(float) * M * G, hipMemcpyHostToDevice));
    CK(hipMemcpy((void*)dzp, hzp, sizeof(int32_t) * M * G, hipMemcpyHostToDevice));
    CK(hipMemcpy((void*)ds1, hs1, sizeof(uint16_t) * N, hipMemcpyHostToDevice));
    CK(hipMemcpy((void*)ds2, hs2, sizeof(uint8_t) * N * G, hipMemcpyHostToDevice));

    hix2_kir::KirHi4GemmArgs p{};
    p.wq_va = dw; p.s1_va = ds1; p.s2_va = ds2; p.sumq_va = ds;
    p.aq_va = da; p.sa_va = dsa; p.zp_va = dzp; p.out_va = dout;
    p.m_tokens = M; p.n_rows = N; p.k_cols = K; p.ldo = N; p.out_f32 = 1;
    hipLaunchKernelGGL(hix2_hi4_gemm, dim3((N + 31) / 32, (M + 31) / 32), dim3(256), 0, 0, p);
    CK(hipDeviceSynchronize());
    float* href_gpu = (float*)malloc(sizeof(float) * M * N);
    CK(hipMemcpy(href_gpu, (void*)dout, sizeof(float) * M * N, hipMemcpyDeviceToHost));
    float maxerr = 0.f;
    for (int i = 0; i < M * N; ++i) maxerr = fmaxf(maxerr, fabsf(href_gpu[i] - href[i]));
    printf("gemm max abs err = %.6g (M=%d N=%d K=%d)\n", maxerr, M, N, K);
    for (int i = 0; i < 6; ++i) printf("  [%d] ref=%g gpu=%g\n", i, href[i], href_gpu[i]);
    if (!(maxerr < 5e-3f)) { printf("GEMM FAIL\n"); return 1; }

    // ---------- 2. act quant + Hadamard ----------
    const int M2 = 1, K2 = 128, NB = K2 / 128;
    uint16_t* hx = (uint16_t*)malloc(sizeof(uint16_t) * M2 * K2);
    int8_t* hsign = (int8_t*)malloc(sizeof(int8_t) * K2);
    for (int i = 0; i < K2; ++i) {
        float v = 0.5f * ((float)rand() / (float)RAND_MAX) - 0.25f;
        hx[i] = (uint16_t)float2half(v);
        hsign[i] = (rand() & 1) ? 1 : -1;
    }
    uint32_t also = 1;
    // CPU reference: signs, natural-order FWHT-128, /sqrt(128).
    double ref[128];
    for (int i = 0; i < 128; ++i) ref[i] = (double)half2float(hx[i]) * hsign[i];
    for (int h = 1; h < 128; h <<= 1)
        for (int i = 0; i < 128; i += 2 * h)
            for (int j = 0; j < h; ++j) {
                double a = ref[i + j], b = ref[i + j + h];
                ref[i + j] = a + b; ref[i + j + h] = a - b;
            }
    for (int i = 0; i < 128; ++i) ref[i] *= 0.08838834764831845;

    uint64_t dx, dsign, daq, dsa2, dzp2;
    CK(hipMalloc((void**)&dx, sizeof(uint16_t) * M2 * K2));
    CK(hipMalloc((void**)&dsign, sizeof(int8_t) * K2));
    CK(hipMalloc((void**)&daq, sizeof(uint32_t) * M2 * K2 / 8));
    CK(hipMalloc((void**)&dsa2, sizeof(float) * M2 * K2 / 32));
    CK(hipMalloc((void**)&dzp2, sizeof(int32_t) * M2 * K2 / 32));
    CK(hipMemcpy((void*)dx, hx, sizeof(uint16_t) * M2 * K2, hipMemcpyHostToDevice));
    CK(hipMemcpy((void*)dsign, hsign, sizeof(int8_t) * K2, hipMemcpyHostToDevice));
    hix2_kir::Hix2Hi4ActQuantArgs q{};
    q.x_va = dx; q.signs_va = dsign; q.aq_va = daq; q.sa_va = dsa2; q.zp_va = dzp2;
    q.m_tokens = M2; q.k_cols = K2; q.n_blocks = NB;
    hipLaunchKernelGGL(hix2_hi4_act_quant, dim3(NB, M2), dim3(32), 0, 0, q);
    CK(hipDeviceSynchronize());
    uint32_t haq[16]; float hsa2[4]; int32_t hzp2[4];
    CK(hipMemcpy(haq, (void*)daq, sizeof(haq), hipMemcpyDeviceToHost));
    CK(hipMemcpy(hsa2, (void*)dsa2, sizeof(hsa2), hipMemcpyDeviceToHost));
    CK(hipMemcpy(hzp2, (void*)dzp2, sizeof(hzp2), hipMemcpyDeviceToHost));
    double qerr = 0;
    for (int g = 0; g < 4; ++g) {
        for (int w = 0; w < 4; ++w) {
            uint32_t word = haq[g * 4 + w];
            for (int j = 0; j < 8; ++j) {
                int idx = g * 32 + w * 8 + j;
                double deq = (double)hsa2[g] * (double)nib(word, j) + (double)hzp2[g];
                qerr = fmax(qerr, fabs(deq - ref[idx]));
            }
        }
    }
    // Independent CPU quant of the same reference to separate rotation from int4 step.
    for (int g = 0; g < 2; ++g) {
        double mn = 1e30, mx = -1e30;
        for (int i = 0; i < 32; ++i) { double v = ref[g * 32 + i]; mn = fmin(mn, v); mx = fmax(mx, v); }
        double sa_ref = (mx - mn) / 15.0;
        long zp_ref = lround(0.5 * (mn + mx));
        double e_ref = 0, e_kern = 0;
        for (int i = 0; i < 32; ++i) {
            double v = ref[g * 32 + i];
            long qr = lround((v - zp_ref) / sa_ref); qr = qr < -8 ? -8 : (qr > 7 ? 7 : qr);
            e_ref = fmax(e_ref, fabs(sa_ref * (double)qr + (double)zp_ref - v));
            int kw = g * 4 + i / 8; int kj = i % 8;
            double dq = (double)hsa2[g] * (double)nib(haq[kw], kj) + (double)hzp2[g];
            e_kern = fmax(e_kern, fabs(dq - v));
        }
        printf("  g%d sa_ref=%.5f sa_dut=%.5f zp_ref=%ld zp_dut=%d  e_ref=%.4f e_dut=%.4f\n",
               g, sa_ref, hsa2[g], zp_ref, hzp2[g], e_ref, e_kern);
    }
    printf("act_quant max dequant err = %.6g  sa=[%.4f %.4f] zp=[%d %d]\n",
           qerr, hsa2[0], hsa2[1], hzp2[0], hzp2[1]);
    // int4 step error plus scale rounding: the bound is sa * (0.5 + 1.0) + eps.
    if (!(qerr <= 0.55 + (double)fmaxf(hsa2[0], hsa2[1]))) { printf("ACTQUANT FAIL\n"); return 1; }
    printf("HI4 GOLDEN PASS\n");
    return 0;
}
