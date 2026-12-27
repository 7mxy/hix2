import Hix2Formal.PpHandoffProof
import Hix2Formal.CodecLayoutProof

/-!
# HI4 v2 Codec, `K_out` Residual, `swz_off` Bijection & `HI2BLOB7` `TP=N` Sharding Proofs

Formalizes and proves the mathematical and addressing invariants across
`kernels/hip/common/hix2_hi4_codec.h`, `kernels/hip/quant/hi4_v2_fused.hip`,
`src/loader/hi4_dequant.zig`, `src/loader/fitq_loader_common.zig`, and
`src/model/qwen4/weights.zig`:

1. **`midrise16 (q + 0.5) × sym15` exact integer/scaled identity**:
   `∑ (2 * q_w + 1) * q_a = 2 * ∑ (q_w * q_a) + ∑ q_a`, proving that
   `sa_sum = 0.5 * sum_a * sa` eliminates the `+0.5` weight zero-point bias losslessly.
   Also covers `midrise16` odd symmetry on `[-8, 7] ↔ [-15, 15]`.
2. **Optional asymmetric activation `zp` identity**:
   `∑ (2 * q_w + 1) * (q_a + zp) = 2 * ∑ (q_w * q_a) + ∑ q_a + zp * (2 * ∑ q_w + G)`
   plus the general scaled identity `∑ (2 * q_w + 1) * (sa * q_a + zp)` and `twos16` comparison.
3. **`K_out` pre-FWHT outlier strip + residual additivity**:
   Pointwise disjoint decomposition (`strip + keep = id`, `strip * keep = 0`),
   dot-product symmetry `⟨strip x, u⟩ = ⟨x, strip u⟩`, exact pre-FWHT overwrite
   equivalence with `hi4_dequant.zig`, and zero double-counting for strictly ascending
   `esc_cols` lists.
4. **`hi4_v2_fused.hip` `swz_off` LDS addressing bijection**:
   Both `kPad20` (`row * 20 + cg * 4`) and XOR swizzle
   (`row * 16 + ((cg ^^^ (row &&& 3)) * 4)`): bounds, injectivity, full `uint4`
   word disjointness, explicit inverse bijection for XOR swizzle, 16-byte (`4 × u32`)
   alignment, bank-group conflict freedom, and `64×128` / `128×128` double-buffer bounds.
5. **`HI2BLOB7` `TP=N` (including non-power-of-2 `TP=3`) balanced partition completeness**:
   `row_shard` (incl. `TILE_HW`-aligned variant), `split_half_row_shard` (fused gate/up),
   and strided `expert_shard` (`ep_rank + oi * ep_world`), all proved pairwise disjoint,
   covering `[0, total)`, balanced (diff `≤ 1`), and instantiated at `TP=3`.
-/

namespace Hix2Formal.Hi4V2

open Hix2Formal.PpHandoff
open Hix2Formal.CodecLayout

/-! ## 1. `midrise16 (q + 0.5) × sym15` & Asymmetric `zp` Identities -/

/-- Exact doubled `midrise16` weight code: `q ∈ [-8, 7]` maps to `2*q + 1 ∈ [-15, 15]`. -/
def midrise2 (qw : Int) : Int :=
  2 * qw + 1

/-- Range & odd-symmetry properties of `midrise16`: `qw ∈ [-8, 7] ↔ 2*qw + 1 ∈ [-15, 15]`. -/
theorem midrise2_bounds (qw : Int) :
    (-8 ≤ qw ∧ qw ≤ 7) ↔ (-15 ≤ midrise2 qw ∧ midrise2 qw ≤ 15) := by
  unfold midrise2
  omega

/-- Exact zero-mean negation symmetry: `midrise2 (-1 - qw) = -midrise2 qw`. -/
theorem midrise2_neg_sym (qw : Int) :
    midrise2 (-1 - qw) = -midrise2 qw := by
  unfold midrise2
  omega

/-- Sum of `q_w` over a group of `(q_w, q_a)` pairs. -/
def sumW : List (Int × Int) → Int
  | [] => 0
  | (qw, _) :: xs => qw + sumW xs

/-- Sum of `q_a` over a group of `(q_w, q_a)` pairs (`sum_a` in `hi4_v2_sa_sum`). -/
def sumA : List (Int × Int) → Int
  | [] => 0
  | (_, qa) :: xs => qa + sumA xs

/-- Raw integer dot product `∑ q_w * q_a` (`acc` in `hi4_v2_group_out`). -/
def sumDot : List (Int × Int) → Int
  | [] => 0
  | (qw, qa) :: xs => qw * qa + sumDot xs

/-- Doubled `midrise16 × sym15` sum `∑ (2*q_w + 1) * q_a`. -/
def sumMidriseSym : List (Int × Int) → Int
  | [] => 0
  | (qw, qa) :: xs => (2 * qw + 1) * qa + sumMidriseSym xs

/-- Doubled `midrise16 × (q_a + zp)` sum `∑ (2*q_w + 1) * (q_a + zp)`. -/
def sumMidriseAsym (zp : Int) : List (Int × Int) → Int
  | [] => 0
  | (qw, qa) :: xs => (2 * qw + 1) * (qa + zp) + sumMidriseAsym zp xs

/-- Doubled scaled `midrise16 × (sa * q_a + zp)` sum `∑ (2*q_w + 1) * (sa * q_a + zp)`. -/
def sumMidriseScaled (sa zp : Int) : List (Int × Int) → Int
  | [] => 0
  | (qw, qa) :: xs => (2 * qw + 1) * (sa * qa + zp) + sumMidriseScaled sa zp xs

/-- `twos16 × (sa * q_a + zp)` sum `∑ q_w * (sa * q_a + zp)`. -/
def sumTwosScaled (sa zp : Int) : List (Int × Int) → Int
  | [] => 0
  | (qw, qa) :: xs => qw * (sa * qa + zp) + sumTwosScaled sa zp xs

/-- Core `midrise16 (q + 0.5) × sym15` exact identity (scaled by 2):
    `∑ (2*q_w + 1) * q_a = 2 * ∑ (q_w * q_a) + ∑ q_a`. -/
theorem midrise16_sym15_identity (pairs : List (Int × Int)) :
    sumMidriseSym pairs = 2 * sumDot pairs + sumA pairs := by
  induction pairs with
  | nil => simp [sumMidriseSym, sumDot, sumA]
  | cons p xs ih =>
    rcases p with ⟨qw, qa⟩
    simp only [sumMidriseSym, sumDot, sumA, ih]
    rw [Int.add_mul, Int.one_mul, Int.mul_assoc, Int.mul_add]
    omega

/-- Scaled `midrise16 × sym15` identity matching `hi4_v2_sa_sum = 0.5 * sum_a * sa`:
    `∑ (2*q_w + 1) * (sa * q_a) = sa * (2 * ∑ q_w * q_a + ∑ q_a)` (multiplied by 2). -/
theorem midrise16_sym15_scaled_identity (sa : Int) (pairs : List (Int × Int)) :
    sumMidriseScaled sa 0 pairs = sa * (2 * sumDot pairs + sumA pairs) := by
  induction pairs with
  | nil => simp [sumMidriseScaled, sumDot, sumA]
  | cons p xs ih =>
    rcases p with ⟨qw, qa⟩
    simp only [sumMidriseScaled, sumDot, sumA, ih, Int.add_zero]
    have hTerm : (2 * qw + 1) * (sa * qa) = sa * (2 * (qw * qa) + qa) := by
      calc (2 * qw + 1) * (sa * qa)
          = (2 * qw) * (sa * qa) + 1 * (sa * qa) := Int.add_mul _ _ _
        _ = (2 * qw) * (sa * qa) + sa * qa := by rw [Int.one_mul]
        _ = sa * (2 * (qw * qa)) + sa * qa := by
            congr 1
            rw [Int.mul_left_comm (2 * qw) sa qa, Int.mul_assoc]
        _ = sa * (2 * (qw * qa) + qa) := (Int.mul_add _ _ _).symm
    have hDist :
        sa * (2 * (qw * qa + sumDot xs) + (qa + sumA xs)) =
        sa * (2 * (qw * qa) + qa) + sa * (2 * sumDot xs + sumA xs) := by
      rw [← Int.mul_add, Int.mul_add 2 (qw * qa) (sumDot xs)]
      congr 1
      omega
    rw [hTerm, hDist]

/-- Optional asymmetric activation `zp` identity (unscaled `sa = 1`, scaled by 2):
    `∑ (2*q_w + 1) * (q_a + zp) = 2 * ∑ (q_w * q_a) + ∑ q_a + zp * (2 * ∑ q_w + G)`. -/
theorem midrise16_asym_zp_identity (zp : Int) (pairs : List (Int × Int)) :
    sumMidriseAsym zp pairs =
      2 * sumDot pairs + sumA pairs + zp * (2 * sumW pairs + Int.ofNat pairs.length) := by
  induction pairs with
  | nil => simp [sumMidriseAsym, sumDot, sumA, sumW]
  | cons p xs ih =>
    rcases p with ⟨qw, qa⟩
    simp only [sumMidriseAsym, sumDot, sumA, sumW, List.length_cons, ih]
    have hLen : Int.ofNat (xs.length + 1) = Int.ofNat xs.length + 1 := rfl
    rw [hLen, Int.mul_add, Int.add_mul, Int.one_mul, Int.mul_assoc 2 qw qa]
    have hZpHead : (2 * qw + 1) * zp = zp * (2 * qw + 1) := Int.mul_comm _ _
    have hDistZp :
        zp * (2 * (qw + sumW xs) + (Int.ofNat xs.length + 1)) =
        zp * (2 * qw + 1) + zp * (2 * sumW xs + Int.ofNat xs.length) := by
      rw [← Int.mul_add, Int.mul_add 2 qw (sumW xs)]
      congr 1
      omega
    rw [hZpHead, hDistZp, Int.mul_add 2 (qw * qa) (sumDot xs)]
    omega

/-- General scaled asymmetric identity matching `hi4_v2_group_out`:
    `2 * ∑ (q_w + 0.5) * (sa * q_a + zp) = sa * (2 * acc + sum_a) + zp * (2 * sum_w + G)`. -/
theorem midrise16_scaled_asym_zp_identity (sa zp : Int) (pairs : List (Int × Int)) :
    sumMidriseScaled sa zp pairs =
      sa * (2 * sumDot pairs + sumA pairs) + zp * (2 * sumW pairs + Int.ofNat pairs.length) := by
  induction pairs with
  | nil => simp [sumMidriseScaled, sumDot, sumA, sumW]
  | cons p xs ih =>
    rcases p with ⟨qw, qa⟩
    simp only [sumMidriseScaled, sumDot, sumA, sumW, List.length_cons, ih]
    have hLen : Int.ofNat (xs.length + 1) = Int.ofNat xs.length + 1 := rfl
    rw [hLen, Int.mul_add (2 * qw + 1) (sa * qa) zp]
    have hSaHead : (2 * qw + 1) * (sa * qa) = sa * (2 * (qw * qa) + qa) := by
      calc (2 * qw + 1) * (sa * qa)
          = (2 * qw) * (sa * qa) + 1 * (sa * qa) := Int.add_mul _ _ _
        _ = (2 * qw) * (sa * qa) + sa * qa := by rw [Int.one_mul]
        _ = sa * (2 * (qw * qa)) + sa * qa := by
            congr 1
            rw [Int.mul_left_comm (2 * qw) sa qa, Int.mul_assoc]
        _ = sa * (2 * (qw * qa) + qa) := (Int.mul_add _ _ _).symm
    have hDistSa :
        sa * (2 * (qw * qa + sumDot xs) + (qa + sumA xs)) =
        sa * (2 * (qw * qa) + qa) + sa * (2 * sumDot xs + sumA xs) := by
      rw [← Int.mul_add, Int.mul_add 2 (qw * qa) (sumDot xs)]
      congr 1
      omega
    have hZpHead : (2 * qw + 1) * zp = zp * (2 * qw + 1) := Int.mul_comm _ _
    have hDistZp :
        zp * (2 * (qw + sumW xs) + (Int.ofNat xs.length + 1)) =
        zp * (2 * qw + 1) + zp * (2 * sumW xs + Int.ofNat xs.length) := by
      rw [← Int.mul_add, Int.mul_add 2 qw (sumW xs)]
      congr 1
      omega
    rw [hSaHead, hDistSa, hZpHead, hDistZp]
    omega

/-- Setting `zp = 0` in `midrise16_asym_zp_identity` recovers `midrise16_sym15_identity`. -/
theorem midrise16_sym_is_zp_zero (pairs : List (Int × Int)) :
    sumMidriseAsym 0 pairs = sumMidriseSym pairs := by
  induction pairs with
  | nil => rfl
  | cons p xs ih =>
    rcases p with ⟨qw, qa⟩
    simp [sumMidriseAsym, sumMidriseSym, ih]

/-- `twos16` (`m = 0`) identity for comparison with `hi4_v2_group_out`. -/
theorem twos16_scaled_zp_identity (sa zp : Int) (pairs : List (Int × Int)) :
    sumTwosScaled sa zp pairs = sa * sumDot pairs + zp * sumW pairs := by
  induction pairs with
  | nil => simp [sumTwosScaled, sumDot, sumW]
  | cons p xs ih =>
    rcases p with ⟨qw, qa⟩
    simp only [sumTwosScaled, sumDot, sumW, ih]
    have h1 : qw * (sa * qa + zp) = sa * (qw * qa) + zp * qw := by
      rw [Int.mul_add, Int.mul_left_comm qw sa qa, Int.mul_comm qw zp]
    rw [h1, Int.mul_add sa, Int.mul_add zp]
    omega

/-! ## 2. `K_out` Pre-FWHT Outlier Strip + Residual Additivity -/

/-- Zero out outlier columns `esc` before the quantized transform path. -/
def stripCols (esc : Nat → Bool) (v : Nat → Int) : Nat → Int :=
  fun j => if esc j then 0 else v j

/-- Keep only outlier columns `esc` for the exact residual path. -/
def keepCols (esc : Nat → Bool) (v : Nat → Int) : Nat → Int :=
  fun j => if esc j then v j else 0

/-- Linear dot product over `[0, k)`. -/
def dotRange (x w : Nat → Int) : Nat → Int
  | 0 => 0
  | k + 1 => dotRange x w k + x k * w k

/-- Sum of exact outlier residual contributions over an explicit `esc_cols` list. -/
def escResidualSum (escCols : List Nat) (x wEsc : Nat → Int) : Int :=
  match escCols with
  | [] => 0
  | c :: cs => x c * wEsc c + escResidualSum cs x wEsc

/-- Pointwise decomposition: stripped + kept recovers the original vector identically. -/
theorem strip_add_keep_eq (esc : Nat → Bool) (v : Nat → Int) (j : Nat) :
    stripCols esc v j + keepCols esc v j = v j := by
  unfold stripCols keepCols
  by_cases h : esc j = true <;> simp [h]

/-- Zero double-counting pointwise: no column contributes to both stripped and kept paths. -/
theorem strip_keep_no_double_count (esc : Nat → Bool) (v : Nat → Int) (j : Nat) :
    stripCols esc v j * keepCols esc v j = 0 := by
  unfold stripCols keepCols
  by_cases h : esc j = true <;> simp [h]

/-- Zeroing activations on `esc` equals zeroing weights on `esc` inside a dot product. -/
theorem dot_strip_symm (esc : Nat → Bool) (x u : Nat → Int) (k : Nat) :
    dotRange (stripCols esc x) u k = dotRange x (stripCols esc u) k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [dotRange, stripCols, ih]
    by_cases h : esc k = true <;> simp [h]

/-- Exact linear reconstruction: stripped dot + kept residual = full dot product. -/
theorem kout_dot_reconstruction (esc : Nat → Bool) (x w : Nat → Int) (k : Nat) :
    dotRange x (stripCols esc w) k + dotRange x (keepCols esc w) k = dotRange x w k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [dotRange]
    have hSplit :
        x k * stripCols esc w k + x k * keepCols esc w k = x k * w k := by
      rw [← Int.mul_add, strip_add_keep_eq]
    omega

/-- Pre-FWHT overwrite equivalence (`src/loader/hi4_dequant.zig` ↔ `hi4_v2_fused.hip`):
    running the quantized GEMM on stripped activations `stripCols esc x` against rotated
    weights `u` and adding exact residual `keepCols esc wEsc` equals the exact dot product
    against the overwritten weight vector `j ↦ if esc j then wEsc j else u j`, with zero
    FWHT leakage onto outlier activations and zero double-counting. -/
theorem kout_pre_fwht_overwrite_exact (esc : Nat → Bool) (x u wEsc : Nat → Int) (k : Nat) :
    dotRange (stripCols esc x) u k + dotRange x (keepCols esc wEsc) k =
      dotRange x (fun j => if esc j then wEsc j else u j) k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [dotRange, stripCols, keepCols]
    by_cases h : esc k = true <;> simp [h] <;> omega

/-- Adding an element outside `cs` to `keepCols` updates `dotRange` by exactly `x c * wEsc c`. -/
private theorem dotRange_keepCols_cons_mem {c k : Nat} {cs : List Nat}
    (hc : c < k) (hNotMem : c ∉ cs) (x wEsc : Nat → Int) :
    dotRange x (keepCols (fun j => (c :: cs).contains j) wEsc) k =
      x c * wEsc c + dotRange x (keepCols (fun j => cs.contains j) wEsc) k := by
  induction k with
  | zero => omega
  | succ k ih =>
    simp only [dotRange]
    by_cases hEq : c = k
    · subst hEq
      have hHead : (c :: cs).contains c = true := by simp
      have hTail : cs.contains c = false := by
        cases hcB : cs.contains c
        · rfl
        · exact absurd (List.contains_iff_mem.mp hcB) hNotMem
      have hRest :
          dotRange x (keepCols (fun j => (c :: cs).contains j) wEsc) c =
            dotRange x (keepCols (fun j => cs.contains j) wEsc) c := by
        have aux : ∀ m, m ≤ c →
            dotRange x (keepCols (fun j => (c :: cs).contains j) wEsc) m =
              dotRange x (keepCols (fun j => cs.contains j) wEsc) m := by
          intro m
          induction m with
          | zero => intro _; rfl
          | succ m ihm =>
            intro hm
            simp only [dotRange, keepCols]
            rw [ihm (by omega)]
            have hNe : m ≠ c := by omega
            have hSame : (c :: cs).contains m = cs.contains m := by
              simp [hNe]
            simp only [hSame]
        exact aux c (Nat.le_refl _)
      simp only [keepCols, hHead, hTail, hRest]
      simp
      omega
    · have hLt : c < k := by omega
      have hSame : (c :: cs).contains k = cs.contains k := by
        simp [Ne.symm hEq]
      simp only [keepCols, hSame]
      rw [ih hLt]
      omega

/-- A strictly ascending in-bounds `esc_cols` list computes the exact `keepCols` dot product
    without double-counting any column. -/
theorem kout_list_sum_eq_keep_dot {escCols : List Nat} {k : Nat}
    (hAsc : StrictlyAscending escCols)
    (hInBounds : ∀ c ∈ escCols, c < k)
    (x wEsc : Nat → Int) :
    escResidualSum escCols x wEsc =
      dotRange x (keepCols (fun j => escCols.contains j) wEsc) k := by
  induction escCols with
  | nil =>
    have aux : ∀ m, dotRange x (keepCols (fun _ => false) wEsc) m = 0 := by
      intro m
      induction m with
      | zero => rfl
      | succ m ih => simp [dotRange, keepCols, ih]
    simpa [escResidualSum] using (aux k).symm
  | cons c cs ih =>
    have hNodup : (c :: cs).Nodup := strictlyAscending_nodup hAsc
    have hNotMem : c ∉ cs := (List.nodup_cons.mp hNodup).1
    have hAscTail : StrictlyAscending cs := (List.pairwise_cons.mp hAsc).2
    have hBoundsTail : ∀ y ∈ cs, y < k := fun y hy => hInBounds y (List.mem_cons_of_mem c hy)
    have hC : c < k := hInBounds c (List.mem_cons_self)
    rw [dotRange_keepCols_cons_mem hC hNotMem x wEsc]
    simp only [escResidualSum]
    rw [ih hAscTail hBoundsTail]

/-! ## 3. `hi4_v2_fused.hip` `swz_off` LDS Addressing Bijection -/

/-- `kPad20` LDS offset from `kernels/hip/quant/hi4_v2_fused.hip:425`: `row * 20 + (cg << 2)`. -/
def swzOffPad20 (row cg : Nat) : Nat :=
  row * 20 + cg * 4

/-- XOR-swizzled LDS offset from `kernels/hip/quant/hi4_v2_fused.hip:426`:
    `row * 16 + ((cg ^ (row & 3)) << 2)`. -/
def swzOffXor (row cg : Nat) : Nat :=
  row * 16 + Nat.xor cg (row &&& 3) * 4

/-- Inverse of `swzOffXor` on `[0, BM) × [0, 4)`. -/
def swzOffXorInv (off : Nat) : Nat × Nat :=
  let row := off / 16
  let col := (off % 16) / 4
  (row, Nat.xor col (row &&& 3))

/-- `row &&& 3 = row % 4` bridges the bitwise HIP expression with modular arithmetic. -/
theorem and3_eq_mod4 (row : Nat) : row &&& 3 = row % 4 := by
  change row &&& (2 ^ 2 - 1) = row % 2 ^ 2
  exact Nat.and_two_pow_sub_one_eq_mod row 2

/-- Helper: `cg < 4` and `m < 4` implies `Nat.xor cg m < 4`. -/
private theorem xor_lt_4 {a b : Nat} (ha : a < 4) (hb : b < 4) : Nat.xor a b < 4 := by
  have h : ∀ x y : Fin 4, Nat.xor x.val y.val < 4 := by decide
  exact h ⟨a, ha⟩ ⟨b, hb⟩

/-- Helper: 2-bit XOR is an involution: `(a ^ b) ^ b = a` for `a, b < 4`. -/
private theorem xor_involution_lt_4 {a b : Nat} (ha : a < 4) (hb : b < 4) :
    Nat.xor (Nat.xor a b) b = a := by
  have h : ∀ x y : Fin 4, Nat.xor (Nat.xor x.val y.val) y.val = x.val := by decide
  exact h ⟨a, ha⟩ ⟨b, hb⟩

/-! ### `kPad20` (`row * 20 + cg * 4`) -/

theorem swzOffPad20_in_bounds {bm row cg : Nat} (hRow : row < bm) (hCg : cg < 4) :
    swzOffPad20 row cg < bm * 20 := by
  unfold swzOffPad20
  omega

theorem swzOffPad20_vec4_in_bounds {bm row cg k : Nat}
    (hRow : row < bm) (hCg : cg < 4) (hk : k < 4) :
    swzOffPad20 row cg + k < bm * 20 := by
  unfold swzOffPad20
  omega

theorem swzOffPad20_injective {r1 r2 c1 c2 : Nat}
    (hC1 : c1 < 4) (hC2 : c2 < 4)
    (hEq : swzOffPad20 r1 c1 = swzOffPad20 r2 c2) :
    r1 = r2 ∧ c1 = c2 := by
  unfold swzOffPad20 at hEq
  omega

theorem swzOffPad20_word_disjoint {r1 r2 c1 c2 k1 k2 : Nat}
    (hC1 : c1 < 4) (hC2 : c2 < 4) (hK1 : k1 < 4) (hK2 : k2 < 4)
    (hEq : swzOffPad20 r1 c1 + k1 = swzOffPad20 r2 c2 + k2) :
    r1 = r2 ∧ c1 = c2 ∧ k1 = k2 := by
  unfold swzOffPad20 at hEq
  omega

theorem swzOffPad20_aligned4 (row cg : Nat) :
    swzOffPad20 row cg % 4 = 0 := by
  unfold swzOffPad20
  omega

theorem swzOffPad20_byte_aligned16 (row cg : Nat) :
    (swzOffPad20 row cg * 4) % 16 = 0 := by
  unfold swzOffPad20
  omega

/-- For any fixed `cg < 4`, every 8 consecutive rows map to 8 distinct 4-bank groups
    (covering all 32 LDS banks conflict-free for `ds_load_b128`). -/
theorem swzOffPad20_bank_group_bijective {r1 r2 cg : Nat}
    (hR1 : r1 < 8) (hR2 : r2 < 8) (_hCg : cg < 4)
    (hEq : (swzOffPad20 r1 cg / 4) % 8 = (swzOffPad20 r2 cg / 4) % 8) :
    r1 = r2 := by
  unfold swzOffPad20 at hEq
  omega

/-! ### XOR swizzle (`row * 16 + ((cg ^ (row & 3)) * 4)`) -/

theorem swzOffXor_in_bounds {bm row cg : Nat} (hRow : row < bm) (hCg : cg < 4) :
    swzOffXor row cg < bm * 16 := by
  unfold swzOffXor
  have hMod : row &&& 3 < 4 := by rw [and3_eq_mod4]; omega
  have hX : Nat.xor cg (row &&& 3) < 4 := xor_lt_4 hCg hMod
  omega

theorem swzOffXor_vec4_in_bounds {bm row cg k : Nat}
    (hRow : row < bm) (hCg : cg < 4) (hk : k < 4) :
    swzOffXor row cg + k < bm * 16 := by
  unfold swzOffXor
  have hMod : row &&& 3 < 4 := by rw [and3_eq_mod4]; omega
  have hX : Nat.xor cg (row &&& 3) < 4 := xor_lt_4 hCg hMod
  omega

theorem swzOffXor_roundtrip {row cg : Nat} (hCg : cg < 4) :
    swzOffXorInv (swzOffXor row cg) = (row, cg) := by
  unfold swzOffXorInv swzOffXor
  have hMod : row &&& 3 < 4 := by rw [and3_eq_mod4]; omega
  have hX : Nat.xor cg (row &&& 3) < 4 := xor_lt_4 hCg hMod
  have hDiv : (row * 16 + Nat.xor cg (row &&& 3) * 4) / 16 = row := by omega
  have hRem : (row * 16 + Nat.xor cg (row &&& 3) * 4) % 16 / 4 = Nat.xor cg (row &&& 3) := by omega
  dsimp only
  rw [hDiv, hRem, xor_involution_lt_4 hCg hMod]

theorem swzOffXor_right_inv {bm off : Nat} (hOff : off < bm * 16) (hAlign : off % 4 = 0) :
    let (row, cg) := swzOffXorInv off
    row < bm ∧ cg < 4 ∧ swzOffXor row cg = off := by
  unfold swzOffXorInv swzOffXor
  dsimp only
  have hRow : off / 16 < bm := by omega
  have hCol : off % 16 / 4 < 4 := by omega
  have hMod : (off / 16) &&& 3 < 4 := by rw [and3_eq_mod4]; omega
  have hCg : Nat.xor (off % 16 / 4) ((off / 16) &&& 3) < 4 := xor_lt_4 hCol hMod
  refine ⟨hRow, hCg, ?_⟩
  rw [xor_involution_lt_4 hCol hMod]
  omega

theorem swzOffXor_injective {r1 r2 c1 c2 : Nat}
    (hC1 : c1 < 4) (hC2 : c2 < 4)
    (hEq : swzOffXor r1 c1 = swzOffXor r2 c2) :
    r1 = r2 ∧ c1 = c2 := by
  have h := congrArg swzOffXorInv hEq
  rw [swzOffXor_roundtrip hC1, swzOffXor_roundtrip hC2] at h
  exact ⟨congrArg Prod.fst h, congrArg Prod.snd h⟩

theorem swzOffXor_word_disjoint {r1 r2 c1 c2 k1 k2 : Nat}
    (hC1 : c1 < 4) (hC2 : c2 < 4) (hK1 : k1 < 4) (hK2 : k2 < 4)
    (hEq : swzOffXor r1 c1 + k1 = swzOffXor r2 c2 + k2) :
    r1 = r2 ∧ c1 = c2 ∧ k1 = k2 := by
  have hMod1 : r1 &&& 3 < 4 := by rw [and3_eq_mod4]; omega
  have hMod2 : r2 &&& 3 < 4 := by rw [and3_eq_mod4]; omega
  have hX1 : Nat.xor c1 (r1 &&& 3) < 4 := xor_lt_4 hC1 hMod1
  have hX2 : Nat.xor c2 (r2 &&& 3) < 4 := xor_lt_4 hC2 hMod2
  unfold swzOffXor at hEq
  have hK : k1 = k2 := by omega
  have hBase : r1 * 16 + Nat.xor c1 (r1 &&& 3) * 4 = r2 * 16 + Nat.xor c2 (r2 &&& 3) * 4 := by
    omega
  have ⟨hr, hc⟩ := swzOffXor_injective hC1 hC2 hBase
  exact ⟨hr, hc, hK⟩

theorem swzOffXor_aligned4 (row cg : Nat) :
    swzOffXor row cg % 4 = 0 := by
  unfold swzOffXor
  omega

theorem swzOffXor_byte_aligned16 (row cg : Nat) :
    (swzOffXor row cg * 4) % 16 = 0 := by
  unfold swzOffXor
  omega

/-- Within every 4-row quad, fixed `cg < 4` maps distinct rows to distinct 4-word bank slots. -/
theorem swzOffXor_col_distinct_within_4rows {r1 r2 cg : Nat}
    (hR1 : r1 < 4) (hR2 : r2 < 4) (hCg : cg < 4)
    (hEq : (swzOffXor r1 cg % 16) / 4 = (swzOffXor r2 cg % 16) / 4) :
    r1 = r2 := by
  unfold swzOffXor at hEq
  have hMod1 : r1 &&& 3 = r1 := by rw [and3_eq_mod4]; omega
  have hMod2 : r2 &&& 3 = r2 := by rw [and3_eq_mod4]; omega
  rw [hMod1, hMod2] at hEq
  have hX1 : Nat.xor cg r1 < 4 := xor_lt_4 hCg hR1
  have hX2 : Nat.xor cg r2 < 4 := xor_lt_4 hCg hR2
  have hXorEq : Nat.xor cg r1 = Nat.xor cg r2 := by omega
  have hCancel : ∀ c a b : Fin 4, Nat.xor c.val a.val = Nat.xor c.val b.val → a.val = b.val := by
    decide
  exact hCancel ⟨cg, hCg⟩ ⟨r1, hR1⟩ ⟨r2, hR2⟩ hXorEq

/-- Double-buffered LDS footprint (tile buffers + `sc[2]` `ScaleBuf` for `CG = 1`, `ASYM = true`)
    fits inside 64 KiB LDS for both `64×128` (`33792 B`) and `128×128` (`45056 B`) tiles. -/
theorem hi4v2_tile_lds_footprints :
    2 * (64 * 20 + 128 * 20) * 4 = 30720 ∧
    2 * (128 * 4 + 128 * 4 + 64 * 4 + 64 * 4) = 3072 ∧
    30720 + 3072 = 33792 ∧
    33792 ≤ 65536 ∧
    2 * (128 * 20 + 128 * 20) * 4 = 40960 ∧
    2 * (128 * 4 + 128 * 4 + 128 * 4 + 128 * 4) = 4096 ∧
    40960 + 4096 = 45056 ∧
    45056 ≤ 65536 ∧
    2 * (128 * 16 + 128 * 16) * 4 = 32768 := by
  decide

/-! ## 4. `HI2BLOB7` `TP=N` (incl. `TP=3`) Balanced Partition Completeness -/

/-! ### 4a. `row_shard` (and `TILE_HW`-aligned variant) -/

/-- `row_shard` partition is pairwise disjoint across all `world` ranks. -/
theorem hi2v7_row_shard_disjoint {r1 r2 total world row : Nat}
    (h1 : shardStart r1 total world ≤ row ∧
          row < shardStart r1 total world + shardCount r1 total world)
    (h2 : shardStart r2 total world ≤ row ∧
          row < shardStart r2 total world + shardCount r2 total world) :
    r1 = r2 :=
  shard_disjoint h1 h2

/-- `row_shard` partition covers `[0, total)` completely for any `world ≥ 1` (incl. `TP=3`). -/
theorem hi2v7_row_shard_covers {total world row : Nat} (hW : 0 < world) (hRow : row < total) :
    ∃ r, r < world ∧
      shardStart r total world ≤ row ∧
      row < shardStart r total world + shardCount r total world :=
  shard_covers hW hRow

/-- `row_shard` total row count equals `total` and is balanced within 1 row. -/
theorem hi2v7_row_shard_sum_and_balanced {total world : Nat} (hW : 0 < world) :
    sumRange (fun r => shardCount r total world) world = total ∧
    ∀ r1 r2, shardCount r1 total world ≤ shardCount r2 total world + 1 :=
  ⟨shardCount_sum_eq_total total world hW, fun r1 r2 => shard_balanced r1 r2 total world⟩

/-- `TILE_HW`-aligned `row_shard`: sharding `nTiles` gives exact `tileHW`-aligned byte rows
    that are pairwise disjoint and cover `[0, nTiles * tileHW)`. -/
theorem hi2v7_row_shard_tile_aligned {nTiles tileHW world row : Nat}
    (hW : 0 < world) (hT : 0 < tileHW) (hRow : row < nTiles * tileHW) :
    ∃ r, r < world ∧
      (shardStart r nTiles world * tileHW) % tileHW = 0 ∧
      (shardCount r nTiles world * tileHW) % tileHW = 0 ∧
      shardStart r nTiles world * tileHW ≤ row ∧
      row < (shardStart r nTiles world + shardCount r nTiles world) * tileHW := by
  have hQ : row / tileHW < nTiles :=
    Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hRow)
  obtain ⟨r, hr, hLo, hHi⟩ := shard_covers hW hQ
  refine ⟨r, hr, Nat.mul_mod_left _ _, Nat.mul_mod_left _ _, ?_, ?_⟩
  · have hMul := Nat.mul_le_mul_right tileHW hLo
    have hDM := Nat.div_add_mod row tileHW
    rw [Nat.mul_comm tileHW (row / tileHW)] at hDM
    omega
  · have hStep : row / tileHW + 1 ≤ shardStart r nTiles world + shardCount r nTiles world := hHi
    have hMul := Nat.mul_le_mul_right tileHW hStep
    rw [Nat.add_mul, Nat.one_mul] at hMul
    have hDM := Nat.div_add_mod row tileHW
    rw [Nat.mul_comm tileHW (row / tileHW)] at hDM
    have hMod : row % tileHW < tileHW := Nat.mod_lt row hT
    omega

/-! ### 4b. `split_half_row_shard` (fused gate/up `[0, 2 * halfRows)`) -/

/-- Membership of row `row` in rank `r`'s `split_half_row_shard` slice of `[0, 2 * halfRows)`. -/
def inSplitHalfShard (r halfRows world row : Nat) : Prop :=
  let lo := shardStart r halfRows world
  let len := shardCount r halfRows world
  (lo ≤ row ∧ row < lo + len) ∨ (halfRows + lo ≤ row ∧ row < halfRows + lo + len)

/-- Upper bound: every rank's `part_off + part_len ≤ halfRows`. -/
theorem split_half_shard_in_half {r halfRows world : Nat} (hr : r < world) (hW : 0 < world) :
    shardStart r halfRows world + shardCount r halfRows world ≤ halfRows := by
  rw [← shardStart_succ]
  calc shardStart (r + 1) halfRows world
      ≤ shardStart world halfRows world := shardStart_mono halfRows world hr
    _ = halfRows := shardStart_end halfRows world hW

/-- Pairwise disjointness across all ranks and both halves. -/
theorem hi2v7_split_half_row_shard_disjoint {r1 r2 halfRows world row : Nat}
    (hW : 0 < world) (hR1 : r1 < world) (hR2 : r2 < world)
    (h1 : inSplitHalfShard r1 halfRows world row)
    (h2 : inSplitHalfShard r2 halfRows world row) :
    r1 = r2 := by
  have hB1 := split_half_shard_in_half (halfRows := halfRows) hR1 hW
  have hB2 := split_half_shard_in_half (halfRows := halfRows) hR2 hW
  unfold inSplitHalfShard at h1 h2
  rcases h1 with h1L | h1U <;> rcases h2 with h2L | h2U
  · exact shard_disjoint h1L h2L
  · omega
  · omega
  · have h1' : shardStart r1 halfRows world ≤ row - halfRows ∧
               row - halfRows < shardStart r1 halfRows world + shardCount r1 halfRows world := by
      omega
    have h2' : shardStart r2 halfRows world ≤ row - halfRows ∧
               row - halfRows < shardStart r2 halfRows world + shardCount r2 halfRows world := by
      omega
    exact shard_disjoint h1' h2'

/-- Complete coverage of `[0, 2 * halfRows)` for any `world ≥ 1` (incl. `TP=3`). -/
theorem hi2v7_split_half_row_shard_covers {halfRows world row : Nat}
    (hW : 0 < world) (hRow : row < 2 * halfRows) :
    ∃ r, r < world ∧ inSplitHalfShard r halfRows world row := by
  by_cases hLt : row < halfRows
  · obtain ⟨r, hr, hLo, hHi⟩ := shard_covers hW hLt
    exact ⟨r, hr, Or.inl ⟨hLo, hHi⟩⟩
  · have hSub : row - halfRows < halfRows := by omega
    obtain ⟨r, hr, hLo, hHi⟩ := shard_covers hW hSub
    refine ⟨r, hr, Or.inr ⟨?_, ?_⟩⟩ <;> omega

/-- Total rows summed across all ranks' split-half slices equals `2 * halfRows`. -/
theorem hi2v7_split_half_row_shard_count_sum (halfRows world : Nat) (hW : 0 < world) :
    sumRange (fun r => 2 * shardCount r halfRows world) world = 2 * halfRows := by
  have hScale : ∀ k, sumRange (fun r => 2 * shardCount r halfRows world) k =
      2 * sumRange (fun r => shardCount r halfRows world) k := by
    intro k
    induction k with
    | zero => simp [sumRange]
    | succ k ih =>
      simp only [sumRange, ih]
      omega
  rw [hScale, shardCount_sum_eq_total halfRows world hW]

/-! ### 4c. `expert_shard` (strided round-robin `ep_rank + oi * ep_world` spec)

These theorems prove the general algebraic round-robin `ep_rank + oi * ep_world`
partition specification (with exact divisibility covered by
`hi2v7_expert_shard_exact_div`). Note that on this branch
`Qwen4Weights.sliceQuantBlob` still returns `UnsupportedHi2V7TpSharding` for
HI2BLOB7 TP sharding, and the v5/v6 `expert_shard` runtime paths require
`total % ep_world = 0`; the unbalanced `TP=3` example below is a spec witness
for the general formula, not a claim of current runtime HI2BLOB7 TP=3 support. -/

/-- Strided expert index owned by rank `epRank` at local index `oi`
    (`src/model/qwen4/weights.zig:2314`: `es.ep_rank + oi * es.ep_world`). -/
def expertIdx (epRank epWorld oi : Nat) : Nat :=
  epRank + oi * epWorld

/-- Exact expert count owned by `epRank` when distributing `total` experts strided across `epWorld`. -/
def expertShardCount (epRank total epWorld : Nat) : Nat :=
  shardCount epRank total epWorld

/-- Every local expert index on rank `epRank` lands strictly inside `[0, total)`. -/
theorem hi2v7_expert_shard_in_bounds {epRank total epWorld oi : Nat}
    (hR : epRank < epWorld) (hOi : oi < expertShardCount epRank total epWorld) :
    expertIdx epRank epWorld oi < total := by
  unfold expertIdx expertShardCount shardCount at *
  have hDM := Nat.div_add_mod total epWorld
  rw [Nat.mul_comm epWorld (total / epWorld)] at hDM
  by_cases hRem : epRank < total % epWorld
  · simp [hRem] at hOi
    have hMul : oi * epWorld ≤ (total / epWorld) * epWorld := Nat.mul_le_mul_right epWorld (by omega)
    omega
  · simp [hRem] at hOi
    have hStep : oi + 1 ≤ total / epWorld := hOi
    have hMul := Nat.mul_le_mul_right epWorld hStep
    rw [Nat.add_mul, Nat.one_mul] at hMul
    omega

/-- Pairwise disjointness & injectivity of `expertIdx` across `(epRank, oi)`. -/
theorem hi2v7_expert_shard_disjoint {r1 r2 oi1 oi2 epWorld : Nat}
    (hR1 : r1 < epWorld) (hR2 : r2 < epWorld)
    (hEq : expertIdx r1 epWorld oi1 = expertIdx r2 epWorld oi2) :
    r1 = r2 ∧ oi1 = oi2 := by
  unfold expertIdx at hEq
  have hW : 0 < epWorld := Nat.lt_of_le_of_lt (Nat.zero_le _) hR1
  have hMod1 : (r1 + oi1 * epWorld) % epWorld = r1 := by
    rw [Nat.add_mod, Nat.mul_mod_left, Nat.add_zero, Nat.mod_mod, Nat.mod_eq_of_lt hR1]
  have hMod2 : (r2 + oi2 * epWorld) % epWorld = r2 := by
    rw [Nat.add_mod, Nat.mul_mod_left, Nat.add_zero, Nat.mod_mod, Nat.mod_eq_of_lt hR2]
  have hR : r1 = r2 := by
    have := congrArg (· % epWorld) hEq
    rw [hMod1, hMod2] at this
    exact this
  subst hR
  have hDiv1 : (r1 + oi1 * epWorld) / epWorld = oi1 := by
    rw [Nat.mul_comm, Nat.add_mul_div_left _ _ hW, Nat.div_eq_of_lt hR1, Nat.zero_add]
  have hDiv2 : (r1 + oi2 * epWorld) / epWorld = oi2 := by
    rw [Nat.mul_comm, Nat.add_mul_div_left _ _ hW, Nat.div_eq_of_lt hR1, Nat.zero_add]
  have hOi : oi1 = oi2 := by
    have := congrArg (· / epWorld) hEq
    rw [hDiv1, hDiv2] at this
    exact this
  exact ⟨rfl, hOi⟩

/-- Complete coverage: every expert `e < total` is owned by a unique `(epRank, oi)`. -/
theorem hi2v7_expert_shard_covers {total epWorld e : Nat} (hW : 0 < epWorld) (he : e < total) :
    ∃ r oi, r < epWorld ∧ oi < expertShardCount r total epWorld ∧ expertIdx r epWorld oi = e := by
  refine ⟨e % epWorld, e / epWorld, Nat.mod_lt e hW, ?_, ?_⟩
  · unfold expertShardCount shardCount
    have hDM := Nat.div_add_mod e epWorld
    have hDMT := Nat.div_add_mod total epWorld
    rw [Nat.mul_comm epWorld (e / epWorld)] at hDM
    rw [Nat.mul_comm epWorld (total / epWorld)] at hDMT
    by_cases hRem : e % epWorld < total % epWorld
    · simp only [hRem, ite_true]
      exact Nat.lt_of_not_ge fun hGe => by
        have hMul := Nat.mul_le_mul_right epWorld hGe
        rw [Nat.add_mul, Nat.one_mul] at hMul
        have hRemT := Nat.mod_lt total hW
        omega
    · simp only [hRem, ite_false, Nat.add_zero]
      exact Nat.lt_of_not_ge fun hGe => by
        have hMul := Nat.mul_le_mul_right epWorld hGe
        omega
  · unfold expertIdx
    have hDM := Nat.div_add_mod e epWorld
    rw [Nat.mul_comm epWorld (e / epWorld)] at hDM
    omega

/-- Exact count sum & balance (diff `≤ 1`) for `expert_shard`. -/
theorem hi2v7_expert_shard_sum_and_balanced {total epWorld : Nat} (hW : 0 < epWorld) :
    sumRange (fun r => expertShardCount r total epWorld) epWorld = total ∧
    ∀ r1 r2, expertShardCount r1 total epWorld ≤ expertShardCount r2 total epWorld + 1 :=
  ⟨shardCount_sum_eq_total total epWorld hW, fun r1 r2 => shard_balanced r1 r2 total epWorld⟩

/-- Exact-divisibility special case (`src/model/qwen4/weights.zig:2301`). -/
theorem hi2v7_expert_shard_exact_div {epRank total epWorld : Nat} (hDiv : total % epWorld = 0) :
    expertShardCount epRank total epWorld = total / epWorld := by
  unfold expertShardCount shardCount
  rw [hDiv]
  simp

/-- Concrete non-power-of-2 `TP=3` specification witness for `row_shard`,
    `split_half_row_shard`, and strided `expert_shard` with `10` items /
    `halfRows = 10` (`20` total fused rows). Does not claim current runtime
    HI2BLOB7 TP=3 support (`sliceQuantBlob` currently rejects it). -/
theorem hi2v7_tp3_all_modes_example :
    -- row_shard(10, TP=3) -> [0,4), [4,7), [7,10)
    shardCount 0 10 3 = 4 ∧ shardCount 1 10 3 = 3 ∧ shardCount 2 10 3 = 3 ∧
    sumRange (fun r => shardCount r 10 3) 3 = 10 ∧
    -- split_half_row_shard(halfRows=10, TP=3) -> counts [8, 6, 6], sum = 20
    sumRange (fun r => 2 * shardCount r 10 3) 3 = 20 ∧
    -- expert_shard(10, EP=3) -> rank 0: {0,3,6,9}, rank 1: {1,4,7}, rank 2: {2,5,8}
    expertIdx 0 3 0 = 0 ∧ expertIdx 0 3 3 = 9 ∧
    expertIdx 1 3 0 = 1 ∧ expertIdx 1 3 2 = 7 ∧
    expertIdx 2 3 0 = 2 ∧ expertIdx 2 3 2 = 8 := by
  decide

end Hix2Formal.Hi4V2
