#ifndef HIX2_RKV_ABI_H
#define HIX2_RKV_ABI_H

#include <stdint.h>

/* Unified HI2-KV rotated KV-cache modes (0=FP16, 1=INT8_PER32, 2=INT8_PLANAR_SYM reserved in kv_o1). */
#ifndef HIX2_KV_MODE_HI2_8B
#define HIX2_KV_MODE_HI2_8B 3u
#endif
#ifndef HIX2_KV_MODE_HI2_6B
#define HIX2_KV_MODE_HI2_6B 4u
#endif
#ifndef HIX2_KV_MODE_HI2_5B
#define HIX2_KV_MODE_HI2_5B 5u
#endif
#ifndef HIX2_KV_MODE_HI2_4B
#define HIX2_KV_MODE_HI2_4B 6u
#endif
#ifndef HIX2_KV_MODE_HI4_KV
#define HIX2_KV_MODE_HI4_KV 7u
#endif
#ifndef HIX2_KV_MODE_FP8_E4M3
#define HIX2_KV_MODE_FP8_E4M3 8u
#endif
#ifndef HIX2_KV_MODE_FP8_E5M2
#define HIX2_KV_MODE_FP8_E5M2 9u
#endif

/* Standalone HI2-KV Wave32 encode/decode round-trip verification args. */
struct Hix2RkvRoundtripArgs {
    uint64_t in_va;      /* const float[n_heads * head_dim] */
    uint64_t packed_va;  /* uint8_t[n_heads * record_bytes] */
    uint64_t out_va;     /* float[n_heads * head_dim] */
    uint32_t n_heads;
    uint32_t head_dim;   /* positive multiple of 64 (even g32 count; 4B-aligned [hi2]/[hi1]) */
    uint32_t kv_mode;    /* HIX2_KV_MODE_HI2_* / HI4_KV */
    uint32_t pad0;
};

#endif /* HIX2_RKV_ABI_H */
