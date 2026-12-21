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
-/
