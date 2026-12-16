import Hix2Formal.Wave32Model
import Hix2Formal.KirLdsProof

/-!
# HIX2 HI2 v6 `cid=9` Vectorized `bn128` & Multi-Row Grouped GEMV Invariants

Formalizes and proves the kernel-IR and runtime dispatch invariants introduced for
Qwen4-35B-A3B HI2 v6 (`u24_tri_f2_k4_d2`, `cid=9`) and `plain8` (`cid=23`):

1. `hix2_v6_decode_store_cid9_4kt` (`kernels/hip/quant/hix2_hi2_v6.h`, `kernels/hip/quant/hi2_v6.hip`):
   - `prev_lane = (lane & 16) | ((lane - 1) & 15)` preserves the 16-lane half-wave `[0..15]` / `[16..31]`
     and is a bijection on `Fin 32` (and each half-wave).
   - Write indices into `lds_w[kw][row]` (`LDS_STRIDE = 136`) are strictly in bounds and pairwise disjoint
     across all active waves, lanes, and unroll steps for both `bm64_bn128_cid9` (`LDS_ROWS = 32`,
     `XOR_HALF_BANK = true`) and `bm32_bn128_cid9` (`LDS_ROWS = 16`, `XOR_HALF_BANK = false`).
   - 32-bank LDS conflict freedom across all 32 lanes of every wave write in both `bm64_bn128_cid9`
     (`XOR_HALF_BANK = true` shifts upper half-wave banks by `+16 mod 32`) and `bm32_bn128_cid9`.
2. `v6_gemv_a8_multi_dot_soa_fast` (`kernels/hip/quant/hi2_v6.hip`):
   - `cid=9` (`row_words = 32`, `cw` rows `0..15`, `fw` rows `16..31`) global word indices stay
     strictly inside tile bounds and disjoint (`cw ≠ fw`), `cid=9` `cw` indices are injective across
     `(rt, wave, r_sub, kt)`, and `blk_scale` word indices stay strictly in bounds.
   - `prev` row wraparound (`wave = 0 ? 15 : wave * 4 - 1`) stays strictly inside `cw` rows `[0..15]`.
3. Grouped Small-M Packing & Qwen4 Routed MoE Dispatch (`hi2_v6_gemm_emit.hip`, `src/model/qwen4/forward.zig`):
   - 32-bit packed `xr_lo`/`xr_hi` and `op_lo`/`op_hi` byte extraction recovers exact per-token indices
     across all 8 packed byte slots (`Fin 8` capacity of `Hix2MoeUniqueGroup`; `hix2_v6_gemv_a8_grouped`
     caps `m_cnt ≤ 6`, whereas dense `m8` uses linear `m_base + m`).
   - Exact `selectV6Bn128Kernel` `bn=128` grid tiling (`((r_total + 127) / 128) * 128 = r_total`) and
     exhaustive, mutually exclusive Qwen4 RDNA2 routed MoE dispatch (`GEMV` outer branch split into
     ungrouped `m=1` vs grouped `2..16`, plus `bm16` / `bm32` / `bm64`).
-/

namespace Hix2Formal.Cid9

open Hix2Formal.KirLds

/-! ## 1. `prev_lane` Half-Wave Shuffle Bijection & `hix2_v6_decode_store_cid9_4kt` -/

/--
Models `(lane & 16u) | ((lane - 1u) & 15u)` with 32-bit unsigned wraparound
(`(lane + 15) % 16` inside each 16-lane half-wave).
-/
def cid9PrevLane (lane : Nat) : Nat :=
  (lane &&& 16) ||| ((lane + 15) &&& 15)

theorem cid9PrevLane_eq_arith (lane : Fin 32) :
    cid9PrevLane lane.val = (lane.val / 16) * 16 + (lane.val + 15) % 16 := by
  revert lane
  decide

theorem cid9PrevLane_lt_32 (lane : Fin 32) : cid9PrevLane lane.val < 32 := by
  revert lane
  decide

theorem cid9PrevLane_same_half_wave (lane : Fin 32) :
    cid9PrevLane lane.val / 16 = lane.val / 16 := by
  revert lane
  decide

theorem cid9PrevLane_bijective (a b : Fin 32)
    (hEq : cid9PrevLane a.val = cid9PrevLane b.val) : a = b := by
  revert a b hEq
  decide

theorem cid9PrevLane_sub1_wraps (lane : Fin 32) (hPos : 0 < lane.val) :
    ((lane.val - 1) &&& 15) = ((lane.val + 15) &&& 15) := by
  revert lane hPos
  decide

/-- `kw` row index in `hix2_v6_decode_store_cid9_4kt` (`XOR_HALF_BANK = true`, `bm64_bn128_cid9`). -/
def cid9Bm64Kw (ln t s : Nat) : Nat :=
  (ln >>> 4) * 16 + 4 * t + (if (ln &&& 16) ≠ 0 then (s ^^^ 2) else s)

/-- `lds_row` column index in `bm64_bn128_cid9` (`LDS_STRIDE = 136`). -/
def cid9Bm64Row (wave ln : Nat) : Nat :=
  wave * 16 + (ln &&& 15)

private theorem lanehi_lo_reconstruct (l1 l2 : Fin 32)
    (hHi : l1.val >>> 4 = l2.val >>> 4)
    (hLo : (l1.val &&& 15) = (l2.val &&& 15)) : l1 = l2 := by
  revert l1 l2 hHi hLo
  decide

private theorem bm64_step_parts (l s : Nat) (hl : l < 32) (hs : s < 4) :
    (l >>> 4) < 2 ∧ (l &&& 15) < 16 ∧
    (if (l &&& 16) ≠ 0 then (s ^^^ 2) else s) < 4 := by
  have h1 : l >>> 4 = l / 16 := Nat.shiftRight_eq_div_pow l 4
  have h2 : (l &&& 15) = l % 16 := Nat.and_two_pow_sub_one_eq_mod l 4
  have hXor : ∀ x : Fin 4, (x.val ^^^ 2) < 4 := by decide
  refine ⟨by omega, by omega, ?_⟩
  split
  · exact hXor ⟨s, hs⟩
  · exact hs

private theorem xor2_inj (s1 s2 : Fin 4) (h : (s1.val ^^^ 2) = (s2.val ^^^ 2)) : s1 = s2 := by
  revert s1 s2 h
  decide

theorem cid9Bm64_in_bounds (wave : Fin 8) (ln : Fin 32) (t s : Fin 4) :
    cid9Bm64Kw ln.val t.val s.val < 32 ∧ cid9Bm64Row wave.val ln.val < 128 := by
  unfold cid9Bm64Kw cid9Bm64Row
  have hp := bm64_step_parts ln.val s.val ln.isLt s.isLt
  omega

theorem cid9Bm64_write_injective (w1 w2 : Fin 8) (l1 l2 : Fin 32) (t1 t2 s1 s2 : Fin 4)
    (hKw : cid9Bm64Kw l1.val t1.val s1.val = cid9Bm64Kw l2.val t2.val s2.val)
    (hRow : cid9Bm64Row w1.val l1.val = cid9Bm64Row w2.val l2.val) :
    w1 = w2 ∧ l1 = l2 ∧ t1 = t2 ∧ s1 = s2 := by
  unfold cid9Bm64Kw at hKw
  unfold cid9Bm64Row at hRow
  have hp1 := bm64_step_parts l1.val s1.val l1.isLt s1.isLt
  have hp2 := bm64_step_parts l2.val s2.val l2.isLt s2.isLt
  have hWave : w1.val = w2.val := by omega
  have hLo : (l1.val &&& 15) = (l2.val &&& 15) := by omega
  have hHi : l1.val >>> 4 = l2.val >>> 4 := by omega
  have hL : l1 = l2 := lanehi_lo_reconstruct l1 l2 hHi hLo
  subst hL
  have hT : t1.val = t2.val := by omega
  have hStep : (if (l1.val &&& 16) ≠ 0 then (s1.val ^^^ 2) else s1.val) =
      (if (l1.val &&& 16) ≠ 0 then (s2.val ^^^ 2) else s2.val) := by omega
  have hS : s1 = s2 := by
    by_cases hc : (l1.val &&& 16) ≠ 0
    · split at hStep
      · exact xor2_inj s1 s2 hStep
      · contradiction
    · split at hStep
      · contradiction
      · exact Fin.ext hStep
  exact ⟨Fin.ext hWave, rfl, Fin.ext hT, hS⟩

/-- 32-bank LDS index for `lds_w[kw][row]` (`LDS_STRIDE = 136`, 4-byte elements). -/
def cid9LdsBank (kw row : Nat) : Nat :=
  ldsBank ((kw * 136 + row) * 4)

private theorem cid9LdsBank_eq (kw row : Nat) :
    cid9LdsBank kw row = (kw * 136 + row) % 32 := by
  unfold cid9LdsBank ldsBank
  omega

private theorem bm64_reduced_bank_ne (s : Fin 4) (l1 l2 : Fin 32) (hNe : l1 ≠ l2) :
    ((if (l1.val &&& 16) ≠ 0 then (s.val ^^^ 2) else s.val) * 8 + (l1.val &&& 15)) % 32 ≠
    ((if (l2.val &&& 16) ≠ 0 then (s.val ^^^ 2) else s.val) * 8 + (l2.val &&& 15)) % 32 := by
  revert s l1 l2 hNe
  decide

theorem cid9Bm64_write_bank_conflict_free (wave : Fin 8) (t s : Fin 4) (l1 l2 : Fin 32)
    (hNe : l1 ≠ l2) :
    cid9LdsBank (cid9Bm64Kw l1.val t.val s.val) (cid9Bm64Row wave.val l1.val) ≠
    cid9LdsBank (cid9Bm64Kw l2.val t.val s.val) (cid9Bm64Row wave.val l2.val) := by
  rw [cid9LdsBank_eq, cid9LdsBank_eq]
  unfold cid9Bm64Kw cid9Bm64Row
  have hRed := bm64_reduced_bank_ne s l1 l2 hNe
  -- Notice `16 * 136 = 68 * 32` and `4 * 136 = 17 * 32`, and `136 % 32 = 8`,
  -- so both `l >>> 4` and `t` drop out modulo 32, leaving `wave * 16 + reduced_bank`.
  omega

/-- `kw` and `lds_row` in `bm32_bn128_cid9` (`LDS_ROWS = 16`, `LDS_STRIDE = 136`, `XOR_HALF_BANK = false`). -/
def cid9Bm32Kw (t s : Nat) : Nat :=
  4 * t + s

def cid9Bm32Row (wave ln : Nat) : Nat :=
  wave * 32 + ln

theorem cid9Bm32_in_bounds (wave : Fin 4) (ln : Fin 32) (t s : Fin 4) :
    cid9Bm32Kw t.val s.val < 16 ∧ cid9Bm32Row wave.val ln.val < 128 := by
  unfold cid9Bm32Kw cid9Bm32Row
  omega

theorem cid9Bm32_write_injective (w1 w2 : Fin 4) (l1 l2 : Fin 32) (t1 t2 s1 s2 : Fin 4)
    (hKw : cid9Bm32Kw t1.val s1.val = cid9Bm32Kw t2.val s2.val)
    (hRow : cid9Bm32Row w1.val l1.val = cid9Bm32Row w2.val l2.val) :
    w1 = w2 ∧ l1 = l2 ∧ t1 = t2 ∧ s1 = s2 := by
  unfold cid9Bm32Kw at hKw
  unfold cid9Bm32Row at hRow
  have ht : t1.val = t2.val := by omega
  have hs : s1.val = s2.val := by omega
  have hw : w1.val = w2.val := by omega
  have hl : l1.val = l2.val := by omega
  exact ⟨Fin.ext hw, Fin.ext hl, Fin.ext ht, Fin.ext hs⟩

theorem cid9Bm32_write_bank_conflict_free (wave : Fin 4) (t s : Fin 4) (l1 l2 : Fin 32)
    (hNe : l1 ≠ l2) :
    cid9LdsBank (cid9Bm32Kw t.val s.val) (cid9Bm32Row wave.val l1.val) ≠
    cid9LdsBank (cid9Bm32Kw t.val s.val) (cid9Bm32Row wave.val l2.val) := by
  rw [cid9LdsBank_eq, cid9LdsBank_eq]
  unfold cid9Bm32Kw cid9Bm32Row
  have hl : l1.val ≠ l2.val := fun h => hNe (Fin.ext h)
  omega

/-! ## 2. `v6_gemv_a8_multi_dot_soa_fast` (`cid=9`) Addressing & `prev` Bounds -/

def cid9PrevRow (wave : Nat) : Nat :=
  if wave = 0 then 15 else wave * 4 - 1

theorem cid9PrevRow_lt_16 (wave : Fin 4) :
    cid9PrevRow wave.val < 16 ∧ cid9PrevRow wave.val = (wave.val * 4 + 15) % 16 := by
  revert wave
  decide

def cid9CwWordIdx (rt wave rSub kt nKt : Nat) : Nat :=
  (rt * 32 + wave * 4 + rSub) * nKt + kt

def cid9FwWordIdx (rt wave rSub kt nKt : Nat) : Nat :=
  (rt * 32 + wave * 4 + 16 + rSub) * nKt + kt

theorem cid9_word_bounds_and_disjoint (rt nRt kt nKt : Nat) (wave rSub : Fin 4)
    (hrt : rt < nRt) (hkt : kt < nKt) :
    cid9CwWordIdx rt wave.val rSub.val kt nKt < nRt * 32 * nKt ∧
    cid9FwWordIdx rt wave.val rSub.val kt nKt < nRt * 32 * nKt ∧
    cid9CwWordIdx rt wave.val rSub.val kt nKt ≠ cid9FwWordIdx rt wave.val rSub.val kt nKt := by
  unfold cid9CwWordIdx cid9FwWordIdx
  have hRowCw : wave.val * 4 + rSub.val < 16 := by omega
  have hRowFw : wave.val * 4 + 16 + rSub.val < 32 := by omega
  have hRt1 : rt + 1 ≤ nRt := hrt
  have hRtStep : (rt + 1) * 32 ≤ nRt * 32 := Nat.mul_le_mul_right 32 hRt1
  have hMulStep : (rt * 32 + (wave.val * 4 + rSub.val) + 1) * nKt ≤ (nRt * 32) * nKt := by
    apply Nat.mul_le_mul_right nKt
    omega
  have hMulStepFw : (rt * 32 + (wave.val * 4 + 16 + rSub.val) + 1) * nKt ≤ (nRt * 32) * nKt := by
    apply Nat.mul_le_mul_right nKt
    omega
  have hAdd1 : (rt * 32 + (wave.val * 4 + rSub.val) + 1) * nKt =
      (rt * 32 + wave.val * 4 + rSub.val) * nKt + nKt := by
    rw [Nat.add_mul, Nat.one_mul, Nat.add_assoc (rt * 32) (wave.val * 4) rSub.val]
  have hAdd2 : (rt * 32 + (wave.val * 4 + 16 + rSub.val) + 1) * nKt =
      (rt * 32 + wave.val * 4 + 16 + rSub.val) * nKt + nKt := by
    have hAssoc : rt * 32 + (wave.val * 4 + 16 + rSub.val) = rt * 32 + wave.val * 4 + 16 + rSub.val := by omega
    rw [Nat.add_mul, Nat.one_mul, hAssoc]
  have hNeRow : rt * 32 + wave.val * 4 + rSub.val + 16 ≤ rt * 32 + wave.val * 4 + 16 + rSub.val := by omega
  have hLeGap : (rt * 32 + wave.val * 4 + rSub.val + 16) * nKt ≤
      (rt * 32 + wave.val * 4 + 16 + rSub.val) * nKt := Nat.mul_le_mul_right nKt hNeRow
  have hExpand : (rt * 32 + wave.val * 4 + rSub.val + 16) * nKt =
      (rt * 32 + wave.val * 4 + rSub.val) * nKt + 16 * nKt := Nat.add_mul _ 16 nKt
  omega

theorem cid9_cw_injective (rt1 rt2 kt1 kt2 nKt : Nat) (w1 w2 r1 r2 : Fin 4)
    (hkt1 : kt1 < nKt) (hkt2 : kt2 < nKt)
    (hEq : cid9CwWordIdx rt1 w1.val r1.val kt1 nKt = cid9CwWordIdx rt2 w2.val r2.val kt2 nKt) :
    rt1 = rt2 ∧ w1 = w2 ∧ r1 = r2 ∧ kt1 = kt2 := by
  unfold cid9CwWordIdx at hEq
  have hKtPos : 0 < nKt := by omega
  have hDiv := congrArg (· / nKt) hEq
  rw [Nat.add_comm ((rt1 * 32 + w1.val * 4 + r1.val) * nKt),
      Nat.add_mul_div_right _ _ hKtPos, Nat.div_eq_of_lt hkt1, Nat.zero_add] at hDiv
  rw [Nat.add_comm ((rt2 * 32 + w2.val * 4 + r2.val) * nKt),
      Nat.add_mul_div_right _ _ hKtPos, Nat.div_eq_of_lt hkt2, Nat.zero_add] at hDiv
  have hRow1 : w1.val * 4 + r1.val < 16 := by omega
  have hRow2 : w2.val * 4 + r2.val < 16 := by omega
  have hRt : rt1 = rt2 := by omega
  subst hRt
  have hWR : w1.val * 4 + r1.val = w2.val * 4 + r2.val := by omega
  have hW : w1.val = w2.val := by omega
  have hR : r1.val = r2.val := by omega
  have hKt : kt1 = kt2 := by
    have hSame : rt1 * 32 + w1.val * 4 + r1.val = rt1 * 32 + w2.val * 4 + r2.val := by omega
    rw [hSame] at hEq
    exact Nat.add_left_cancel hEq
  exact ⟨rfl, Fin.ext hW, Fin.ext hR, hKt⟩

def blkScaleIdx (rt wave rSub b nBk : Nat) : Nat :=
  (rt * 16 + wave * 4 + rSub) * nBk + b

theorem blkScale_in_bounds (rt nRt b nBk : Nat) (wave rSub : Fin 4)
    (hrt : rt < nRt) (hb : b < nBk) :
    blkScaleIdx rt wave.val rSub.val b nBk < (nRt * 16) * nBk := by
  unfold blkScaleIdx
  have hRow : wave.val * 4 + rSub.val < 16 := by omega
  have h1 : rt + 1 ≤ nRt := hrt
  have h2 : (rt + 1) * 16 ≤ nRt * 16 := Nat.mul_le_mul_right 16 h1
  have h3 : rt * 16 + wave.val * 4 + rSub.val + 1 ≤ nRt * 16 := by omega
  have h4 : (rt * 16 + wave.val * 4 + rSub.val + 1) * nBk ≤ (nRt * 16) * nBk :=
    Nat.mul_le_mul_right nBk h3
  rw [Nat.add_mul, Nat.one_mul] at h4
  omega

/-! ## 3. Grouped Small-M Byte Packing & Routed MoE Dispatch Partitioning -/

def pack4Bytes (b0 b1 b2 b3 : Nat) : Nat :=
  b0 + b1 * 256 + b2 * 65536 + b3 * 16777216

def extractBytePair (lo hi m : Nat) : Nat :=
  ((if m < 4 then lo else hi) >>> ((m &&& 3) * 8)) &&& 255

theorem extractBytePair_roundtrip (b0 b1 b2 b3 b4 b5 b6 b7 : Nat)
    (h0 : b0 < 256) (h1 : b1 < 256) (h2 : b2 < 256) (h3 : b3 < 256)
    (h4 : b4 < 256) (h5 : b5 < 256) (h6 : b6 < 256) (h7 : b7 < 256) (m : Fin 8) :
    extractBytePair (pack4Bytes b0 b1 b2 b3) (pack4Bytes b4 b5 b6 b7) m.val =
      match m.val with
      | 0 => b0 | 1 => b1 | 2 => b2 | 3 => b3
      | 4 => b4 | 5 => b5 | 6 => b6 | _ => b7 := by
  unfold extractBytePair pack4Bytes
  have hAndMod : ∀ x : Nat, (x &&& 255) = x % 256 := fun x => Nat.and_two_pow_sub_one_eq_mod x 8
  have hShiftMod : ∀ x k : Nat, (x >>> k) = x / (2 ^ k) := fun x k => Nat.shiftRight_eq_div_pow x k
  rcases m with ⟨mv, hm⟩
  match mv with
  | 0 => simp [hAndMod, hShiftMod]; omega
  | 1 => simp [hAndMod, hShiftMod]; omega
  | 2 => simp [hAndMod, hShiftMod]; omega
  | 3 => simp [hAndMod, hShiftMod]; omega
  | 4 => simp [hAndMod, hShiftMod]; omega
  | 5 => simp [hAndMod, hShiftMod]; omega
  | 6 => simp [hAndMod, hShiftMod]; omega
  | 7 => simp [hAndMod, hShiftMod]; omega

/-- Exact `selectV6Bn128Kernel` `bn=128` grid count covers `r_total` with zero tail overflow. -/
theorem selectV6Bn128_exact_grid (rTotal : Nat)
    (hGe : 128 ≤ rTotal) (hDiv : rTotal % 128 = 0) :
    0 < (rTotal + 127) / 128 ∧ ((rTotal + 127) / 128) * 128 = rTotal := by
  omega

/--
Models Qwen4 RDNA2 non-EP routed HI2 v6 MoE outer GEMV admission (`submitRoutedMoe`
`src/model/qwen4/forward.zig`): `m_tokens <= 8 or use_v6_grouped`.
-/
def qwen4Rdna2MoeOuterGemv (mTokens topK : Nat) (scratchOk : Bool) : Bool :=
  (mTokens ≤ 8) || (2 ≤ mTokens && mTokens * topK ≤ 128 && scratchOk)

/--
Models inner `use_v6_grouped` check (`m_tokens >= 2 and pairs <= 128 and scratchOk`
for non-EP v6 MoE): `mTokens = 1` selects ungrouped `v6_gemv_a8*`, while
`2 ≤ mTokens ≤ 16` (`pairs ≤ 128` for `topK = 8`) selects `v6_gemv_a8_grouped`.
-/
def qwen4Rdna2MoeInnerGrouped (mTokens topK : Nat) (scratchOk : Bool) : Bool :=
  2 ≤ mTokens && mTokens * topK ≤ 128 && scratchOk

/--
Models Qwen4 RDNA2 non-EP routed HI2 v6 MoE tile tier in `submitRoutedMoe` (`forward.zig`):
- `0`: GEMV dispatch branch (inner-split between ungrouped and `v6_gemv_a8_grouped`)
- `1`: `tile_bm = 16` (`v6_gemm_a8_bm16`)
- `2`: `tile_bm = 32` (`v6_gemm_a8_bm32_bn128_cid9`)
- `3`: `tile_bm = 64` (`v6_gemm_a8_bm64_bn128_cid9`)
-/
def qwen4Rdna2MoeTier (mTokens nExp topK : Nat) (scratchOk : Bool) : Nat :=
  let pairs := mTokens * topK
  if qwen4Rdna2MoeOuterGemv mTokens topK scratchOk then 0
  else if pairs ≤ nExp * 2 then 1
  else if pairs ≤ nExp * 12 then 2
  else 3

theorem qwen4Rdna2MoeTier_in_range (mTokens nExp topK : Nat) (scratchOk : Bool) :
    qwen4Rdna2MoeTier mTokens nExp topK scratchOk < 4 := by
  unfold qwen4Rdna2MoeTier
  dsimp only
  split
  · decide
  · split
    · decide
    · split <;> decide

theorem qwen4Rdna2Moe_gemv_split (mTokens : Nat) (scratchOk : Bool) :
    (qwen4Rdna2MoeTier 1 256 8 scratchOk = 0 ∧ qwen4Rdna2MoeInnerGrouped 1 8 scratchOk = false) ∧
    (2 ≤ mTokens → mTokens ≤ 16 → scratchOk = true →
      qwen4Rdna2MoeTier mTokens 256 8 scratchOk = 0 ∧ qwen4Rdna2MoeInnerGrouped mTokens 8 scratchOk = true) := by
  unfold qwen4Rdna2MoeTier qwen4Rdna2MoeOuterGemv qwen4Rdna2MoeInnerGrouped
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · cases scratchOk <;> decide
  · cases scratchOk <;> decide
  · intro hGe hLe hScr
    subst hScr
    have hGrp : (2 ≤ mTokens && mTokens * 8 ≤ 128 && true) = true := by
      simp [Bool.and_eq_true]
      omega
    refine ⟨?_, hGrp⟩
    split
    · rfl
    · exfalso
      rename_i hNot
      simp [hGrp] at hNot

theorem qwen4Rdna2MoeTier_qwen4_cases (mTokens : Nat) (scratchOk : Bool) :
    (1 ≤ mTokens → mTokens ≤ 16 → scratchOk = true → qwen4Rdna2MoeTier mTokens 256 8 scratchOk = 0) ∧
    (17 ≤ mTokens → mTokens ≤ 64 → qwen4Rdna2MoeTier mTokens 256 8 scratchOk = 1) ∧
    (65 ≤ mTokens → mTokens ≤ 384 → qwen4Rdna2MoeTier mTokens 256 8 scratchOk = 2) ∧
    (385 ≤ mTokens → qwen4Rdna2MoeTier mTokens 256 8 scratchOk = 3) := by
  unfold qwen4Rdna2MoeTier qwen4Rdna2MoeOuterGemv
  dsimp only
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro hGe hLe hScr
    subst hScr
    split
    · rfl
    · exfalso
      rename_i hNot
      have hOr : mTokens ≤ 8 ∨ (2 ≤ mTokens ∧ mTokens * 8 ≤ 128) := by omega
      rcases hOr with hm8 | hm2
      · simp [hm8] at hNot
      · simp [hm2.1, hm2.2] at hNot
  · intro hGe hLe
    have hNot : ¬(mTokens ≤ 8) := by omega
    have hNotPairs : ¬(mTokens * 8 ≤ 128) := by omega
    have hLePairs : mTokens * 8 ≤ 256 * 2 := by omega
    simp [hNot, hNotPairs, hLePairs]
  · intro hGe hLe
    have hNot : ¬(mTokens ≤ 8) := by omega
    have hNotPairs : ¬(mTokens * 8 ≤ 128) := by omega
    have hNotBm16 : ¬(mTokens * 8 ≤ 256 * 2) := by omega
    have hLeBm32 : mTokens * 8 ≤ 256 * 12 := by omega
    simp [hNot, hNotPairs, hNotBm16, hLeBm32]
  · intro hGe
    have hNot : ¬(mTokens ≤ 8) := by omega
    have hNotPairs : ¬(mTokens * 8 ≤ 128) := by omega
    have hNotBm16 : ¬(mTokens * 8 ≤ 256 * 2) := by omega
    have hNotBm32 : ¬(mTokens * 8 ≤ 256 * 12) := by omega
    simp [hNot, hNotPairs, hNotBm16, hNotBm32]

end Hix2Formal.Cid9
