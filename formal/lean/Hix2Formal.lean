import Hix2Formal.Wave32Model
import Hix2Formal.GlpVerifyProof
import Hix2Formal.P2pRingProof
import Hix2Formal.MegaSyncProof
import Hix2Formal.KirLdsProof
import Hix2Formal.Qwen4Invariants
import Hix2Formal.Cid9Proof
import Hix2Formal.KirGgmlProof
import Hix2Formal.DFlash2VerifyProof
import Hix2Formal.GraphExecProof
import Hix2Formal.VcnVisionProof
import Hix2Formal.SpecVerifyProof
import Hix2Formal.PpHandoffProof
import Hix2Formal.KvRingArbiterProof
import Hix2Formal.CodecLayoutProof
import Hix2Formal.Hi4V2Proof

/-!
# HIX2 Formal Verification Suite (`Hix2Formal`)

Zero-runtime, zero-Mathlib Lean 4 (`v4.36.0`) formal verification suite for `hix2`:
- `Hix2Formal.Wave32Model`: AMDGCN Wave32 `EXEC` mask/uniformity, wait counters, cache scopes,
  and happens-before (`HB`) semantics
- `Hix2Formal.P2pRingProof`: Push-only double-buffered P2P ring slot non-aliasing, 32-bit
  wraparound sequence ordering, peer-first/self-last announce, `vscnt(0)` drain, and
  reader acquire cache visibility (`hix2_p2p_common.h`)
- `Hix2Formal.MegaSyncProof`: Persistent megakernel generation/abort encoding, flat and
  8-group striped tree barrier safety & deadlock freedom, and bounded abort/invalidation
  (`hix2_mega_sync.h`)
- `Hix2Formal.KirLdsProof`: XOR LDS swizzle injectivity, `frag_off`/`store_off` consistency,
  32-bank conflict freedom across all row-groups, and `NBUF=2` double-buffer `kir_run_k_loop`
  race freedom (`hix2_kir_sched.h`, `hix2_kir_gemm.h`)
- `Hix2Formal.KirGgmlProof`: Unified GGML K-first `ROW_GROUP=64` plane bounds/injectivity & 6-kind layout
  validity, GDN V-head un-tiling bijection, unsigned-offset `x_sum` dot-product equivalence,
  `x_lds[32][12]` staging alignment & `cta_sk4` split-K coverage (`hix2_kir_ggml.h`,
  `src/loader/ggml_quant.zig`, `src/model/qwen4/pack_gguf.zig`)
- `Hix2Formal.SpecVerify`: Exact integer/scaled-mass discrete rejection sampling conservation,
  zero-rejection identity when `q = p`, speculative prefix verification bounds, `lastTargetRow`
  rollback safety, and confidence-gating shortening invariants
- `Hix2Formal.PpHandoff`: Monotone 32-bit wraparound `ppSeqBefore`, non-zero initial sequence,
  double-buffer slot non-aliasing, acyclic `S`-stage pipeline DAG deadlock freedom & progress,
  contiguous layer partitioning soundness, and balanced `TP=N` remainder sharding
- `Hix2Formal.KvRingArbiter`: SWA speculative ring anti-aliasing (`C ≥ W + D`) with explicit
  `C = W` collision counterexample, `KirKvO1` ring & Tier-0/Tier-1 disjointness, and
  `VramBudgetArbiter` per-class `VramLedger` grant/release/`grantWithReclaim` conservation invariants
- `Hix2Formal.CodecLayout`: `HI2 v7` / `FITQ 2.0` `input_major` AoS & uniform SoA bijections,
  Tier-1 `K_out` strictly ascending index uniqueness, signed `int4` 8-nibble `BitVec 32`
  pack/unpack bijection, and parameterized `W4A4` LDS tile addressing (`WPAD=17`
  bank-conflict-free + RDNA3 `WPAD=20` 16B-aligned, `BM=64`/`BN=128` staging)
- `Hix2Formal.Hi4V2`: `midrise16 (q + 0.5) × sym15` & asymmetric `zp` exact identities,
  `K_out` pre-FWHT outlier strip + overwrite residual additivity without double-counting,
  `hi4_v2_fused.hip` `swz_off` (`kPad20` & XOR swizzle) LDS bijection + 16B alignment, and
  `HI2BLOB7` `TP=N` (incl. `TP=3`) balanced `row_shard` / `split_half_row_shard` /
  `expert_shard` partition completeness
-/
