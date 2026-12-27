/-!
# Codec Layout, Signed `int4` Packing & RDNA3 `WPAD=20` LDS Addressing Proofs

Formalizes and proves the memory-layout and bit-packing invariants across
`abi/common/hix2_hi2_v7_abi.h`, `kernels/hip/quant/hi2_v7.hip`, and
`kernels/hip/quant/w4a4_prefill.hip`:
1. `HI2 v7` / `FITQ 2.0` `input_major` AoS (`kt * n_rt + rt`, plus full 3D
   `(kt * n_rt + rt) * n_words + w`) and uniform SoA (`(kt * n_words + w) * n_rt + rt`)
   bijections (injective, bounded, exact inverse round-trip), plus Tier-1 `K_out`
   strictly ascending index uniqueness and length bound.
2. Signed `int4` (`HI4` / `W4A4`) two's-complement `BitVec 4` ↔ `[-8, 7]` bijection
   (explicitly verifying `-8`, `-1`, `0`, `+7`) and 8-nibble `BitVec 32` pack/unpack
   bijection (zero `bv_decide`, zero `ofReduceBool`).
3. RDNA3 `W4A4` `WPAD=20` 16B-aligned LDS tile addressing (`row * 20 + word`):
   injectivity, `< 320` words per tile (`1,280 B`), `(row * 80) % 16 = 0` alignment,
   and 16 tiles = `20,480 B ≤ 32,768 B` (32 KiB LDS).
-/

namespace Hix2Formal.CodecLayout

/-! ## 1. `HI2 v7` / `FITQ 2.0` `input_major` AoS & SoA Bijections -/

/-- `input_major` 2D AoS tile index `kt * nRt + rt`. -/
def aosTileIdx (nRt kt rt : Nat) : Nat :=
  kt * nRt + rt

/-- Inverse of `aosTileIdx`. -/
def aosTileUnpair (nRt idx : Nat) : Nat × Nat :=
  (idx / nRt, idx % nRt)

theorem aosTileIdx_lt_total {nKt nRt kt rt : Nat}
    (hkt : kt < nKt) (hrt : rt < nRt) :
    aosTileIdx nRt kt rt < nKt * nRt := by
  unfold aosTileIdx
  have hStep : (kt + 1) * nRt ≤ nKt * nRt := Nat.mul_le_mul_right nRt hkt
  rw [Nat.add_mul, Nat.one_mul] at hStep
  omega

theorem aosTile_roundtrip {nRt kt rt : Nat} (hrt : rt < nRt) :
    aosTileUnpair nRt (aosTileIdx nRt kt rt) = (kt, rt) := by
  unfold aosTileUnpair aosTileIdx
  have hPos : 0 < nRt := Nat.lt_of_le_of_lt (Nat.zero_le _) hrt
  have hDiv : (kt * nRt + rt) / nRt = kt := by
    rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_div_left _ _ hPos, Nat.div_eq_of_lt hrt, Nat.zero_add]
  have hMod : (kt * nRt + rt) % nRt = rt := by
    rw [Nat.add_mod, Nat.mul_mod_left, Nat.zero_add, Nat.mod_mod, Nat.mod_eq_of_lt hrt]
  exact Prod.ext hDiv hMod

theorem aosTileIdx_inv_right {nRt idx : Nat} (_hPos : 0 < nRt) :
    let (kt, rt) := aosTileUnpair nRt idx
    aosTileIdx nRt kt rt = idx := by
  simp only [aosTileUnpair, aosTileIdx]
  have h := Nat.div_add_mod idx nRt
  rw [Nat.mul_comm] at h
  exact h

theorem aosTileIdx_injective {nRt kt1 kt2 rt1 rt2 : Nat}
    (hrt1 : rt1 < nRt) (hrt2 : rt2 < nRt)
    (hEq : aosTileIdx nRt kt1 rt1 = aosTileIdx nRt kt2 rt2) :
    kt1 = kt2 ∧ rt1 = rt2 := by
  have h := congrArg (aosTileUnpair nRt) hEq
  rw [aosTile_roundtrip hrt1, aosTile_roundtrip hrt2] at h
  exact ⟨congrArg Prod.fst h, congrArg Prod.snd h⟩

/-- Full 3D `input_major` AoS word index `(kt * nRt + rt) * nWords + w`. -/
def aosWordIdx (nRt nWords kt rt w : Nat) : Nat :=
  (kt * nRt + rt) * nWords + w

theorem aosWordIdx_lt_total {nKt nRt nWords kt rt w : Nat}
    (hkt : kt < nKt) (hrt : rt < nRt) (hw : w < nWords) :
    aosWordIdx nRt nWords kt rt w < nKt * nRt * nWords := by
  unfold aosWordIdx
  have hTile : kt * nRt + rt < nKt * nRt := aosTileIdx_lt_total hkt hrt
  have hStep : (kt * nRt + rt + 1) * nWords ≤ (nKt * nRt) * nWords :=
    Nat.mul_le_mul_right nWords hTile
  rw [Nat.add_mul, Nat.one_mul] at hStep
  omega

theorem aosWordIdx_roundtrip {nRt nWords kt rt w : Nat}
    (hrt : rt < nRt) (hw : w < nWords) :
    let idx := aosWordIdx nRt nWords kt rt w
    let t := idx / nWords
    (t / nRt, t % nRt, idx % nWords) = (kt, rt, w) := by
  have hWpos : 0 < nWords := Nat.lt_of_le_of_lt (Nat.zero_le _) hw
  have hT : aosWordIdx nRt nWords kt rt w / nWords = aosTileIdx nRt kt rt := by
    unfold aosWordIdx aosTileIdx
    rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_div_left _ _ hWpos, Nat.div_eq_of_lt hw, Nat.zero_add]
  have hW : aosWordIdx nRt nWords kt rt w % nWords = w := by
    unfold aosWordIdx
    rw [Nat.add_mod, Nat.mul_mod_left, Nat.zero_add, Nat.mod_mod, Nat.mod_eq_of_lt hw]
  dsimp only
  rw [hT, hW]
  have hPair := aosTile_roundtrip (kt := kt) hrt
  unfold aosTileUnpair at hPair
  have hKt : aosTileIdx nRt kt rt / nRt = kt := congrArg Prod.fst hPair
  have hRt : aosTileIdx nRt kt rt % nRt = rt := congrArg Prod.snd hPair
  rw [hKt, hRt]

theorem aosWordIdx_injective {nRt nWords kt1 kt2 rt1 rt2 w1 w2 : Nat}
    (hrt1 : rt1 < nRt) (hrt2 : rt2 < nRt)
    (hw1 : w1 < nWords) (hw2 : w2 < nWords)
    (hEq : aosWordIdx nRt nWords kt1 rt1 w1 = aosWordIdx nRt nWords kt2 rt2 w2) :
    kt1 = kt2 ∧ rt1 = rt2 ∧ w1 = w2 := by
  have h1 := aosWordIdx_roundtrip (kt := kt1) hrt1 hw1
  have h2 := aosWordIdx_roundtrip (kt := kt2) hrt2 hw2
  simp only [hEq] at h1
  rw [h2] at h1
  cases h1
  exact ⟨rfl, rfl, rfl⟩

/-- Uniform `input_major` SoA word index `(kt * nWords + w) * nRt + rt`. -/
def soaWordIdx (nRt nWords kt w rt : Nat) : Nat :=
  (kt * nWords + w) * nRt + rt

theorem soaWordIdx_lt_total {nKt nRt nWords kt w rt : Nat}
    (hkt : kt < nKt) (hw : w < nWords) (hrt : rt < nRt) :
    soaWordIdx nRt nWords kt w rt < nKt * nWords * nRt := by
  unfold soaWordIdx
  have hPair : kt * nWords + w < nKt * nWords := aosTileIdx_lt_total hkt hw
  have hStep : (kt * nWords + w + 1) * nRt ≤ (nKt * nWords) * nRt :=
    Nat.mul_le_mul_right nRt hPair
  rw [Nat.add_mul, Nat.one_mul] at hStep
  omega

theorem soaWordIdx_roundtrip {nRt nWords kt w rt : Nat}
    (hw : w < nWords) (hrt : rt < nRt) :
    let idx := soaWordIdx nRt nWords kt w rt
    let g := idx / nRt
    (g / nWords, g % nWords, idx % nRt) = (kt, w, rt) := by
  have hRpos : 0 < nRt := Nat.lt_of_le_of_lt (Nat.zero_le _) hrt
  have hG : soaWordIdx nRt nWords kt w rt / nRt = aosTileIdx nWords kt w := by
    unfold soaWordIdx aosTileIdx
    rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_div_left _ _ hRpos, Nat.div_eq_of_lt hrt, Nat.zero_add]
  have hR : soaWordIdx nRt nWords kt w rt % nRt = rt := by
    unfold soaWordIdx
    rw [Nat.add_mod, Nat.mul_mod_left, Nat.zero_add, Nat.mod_mod, Nat.mod_eq_of_lt hrt]
  dsimp only
  rw [hG, hR]
  have hPair := aosTile_roundtrip (kt := kt) hw
  unfold aosTileUnpair at hPair
  have hKt : aosTileIdx nWords kt w / nWords = kt := congrArg Prod.fst hPair
  have hW : aosTileIdx nWords kt w % nWords = w := congrArg Prod.snd hPair
  rw [hKt, hW]

theorem soaWordIdx_inv_right {nRt nWords idx : Nat}
    (_hRpos : 0 < nRt) (_hWpos : 0 < nWords) :
    let g := idx / nRt
    soaWordIdx nRt nWords (g / nWords) (g % nWords) (idx % nRt) = idx := by
  simp only [soaWordIdx]
  have h1 := Nat.div_add_mod (idx / nRt) nWords
  rw [Nat.mul_comm] at h1
  rw [h1]
  have h2 := Nat.div_add_mod idx nRt
  rw [Nat.mul_comm] at h2
  exact h2

theorem soaWordIdx_injective {nRt nWords kt1 kt2 w1 w2 rt1 rt2 : Nat}
    (hw1 : w1 < nWords) (hw2 : w2 < nWords)
    (hrt1 : rt1 < nRt) (hrt2 : rt2 < nRt)
    (hEq : soaWordIdx nRt nWords kt1 w1 rt1 = soaWordIdx nRt nWords kt2 w2 rt2) :
    kt1 = kt2 ∧ w1 = w2 ∧ rt1 = rt2 := by
  have h1 := soaWordIdx_roundtrip (kt := kt1) hw1 hrt1
  have h2 := soaWordIdx_roundtrip (kt := kt2) hw2 hrt2
  simp only [hEq] at h1
  rw [h2] at h1
  cases h1
  exact ⟨rfl, rfl, rfl⟩

/-- AoS and uniform SoA layouts occupy the exact same total word count. -/
theorem aos_soa_same_footprint (nKt nRt nWords : Nat) :
    nKt * nRt * nWords = nKt * nWords * nRt := by
  rw [Nat.mul_assoc, Nat.mul_comm nRt nWords, ← Nat.mul_assoc]

/-! ## 2. Tier-1 `K_out` Strictly Ascending Index Uniqueness -/

/-- Strictly ascending `out_idx[k_out]` specification (`Hix2Hi2V7Desc`). -/
def StrictlyAscending (xs : List Nat) : Prop :=
  xs.Pairwise (· < ·)

theorem strictlyAscending_nodup {xs : List Nat} (h : StrictlyAscending xs) :
    xs.Nodup :=
  List.Pairwise.imp (fun hLt => Nat.ne_of_lt hLt) h

theorem strictlyAscending_get_lt {xs : List Nat} (h : StrictlyAscending xs)
    {i j : Nat} (hi : i < xs.length) (hj : j < xs.length) (hij : i < j) :
    xs[i] < xs[j] := by
  induction h generalizing i j with
  | nil => simp at hi
  | cons hHead _ ih =>
    cases i with
    | zero =>
      cases j with
      | zero => omega
      | succ j' =>
        simp only [List.getElem_cons_zero, List.getElem_cons_succ]
        exact hHead _ (List.getElem_mem (by simp at hj; omega))
    | succ i' =>
      cases j with
      | zero => omega
      | succ j' =>
        simp only [List.getElem_cons_succ]
        exact ih (by simp at hi; omega) (by simp at hj; omega) (by omega)

theorem strictlyAscending_get_injective {xs : List Nat} (h : StrictlyAscending xs)
    {i j : Nat} (hi : i < xs.length) (hj : j < xs.length)
    (hEq : xs[i] = xs[j]) :
    i = j := by
  rcases Nat.lt_trichotomy i j with hLt | hEqIdx | hGt
  · have := strictlyAscending_get_lt h hi hj hLt
    omega
  · exact hEqIdx
  · have := strictlyAscending_get_lt h hj hi hGt
    omega

/-- A strictly ascending list whose elements are all `< kCols` has length `≤ kCols`. -/
theorem strictlyAscending_length_le_bound {xs : List Nat} {kCols : Nat}
    (hAsc : StrictlyAscending xs)
    (hBnd : ∀ x ∈ xs, x < kCols) :
    xs.length ≤ kCols := by
  have aux : ∀ (lo : Nat) (ys : List Nat),
      ys.Pairwise (· < ·) →
      (∀ y ∈ ys, lo ≤ y) →
      (∀ y ∈ ys, y < kCols) →
      ys.length ≤ kCols - lo := by
    intro lo ys
    induction ys generalizing lo with
    | nil => intro _ _ _; exact Nat.zero_le _
    | cons y rest ih =>
      intro hP hLo hHi
      cases hP with
      | cons hHead hTail =>
        have hyLo : lo ≤ y := hLo y (by simp)
        have hyHi : y < kCols := hHi y (by simp)
        have hRest := ih (y + 1) hTail
          (fun z hz => Nat.succ_le_of_lt (hHead z hz))
          (fun z hz => hHi z (by simp [hz]))
        simp only [List.length_cons]
        omega
  have := aux 0 xs hAsc (fun _ _ => Nat.zero_le _) hBnd
  omega

/-! ## 3. Signed `int4` (`HI4` / `W4A4`) 8-Nibble `BitVec 32` Pack/Unpack Bijection -/

/-- Encode signed integer `q ∈ [-8, 7]` into a 4-bit two's-complement nibble. -/
def encodeI4 (q : Int) : BitVec 4 :=
  BitVec.ofInt 4 q

/-- Decode a 4-bit two's-complement nibble into a signed integer in `[-8, 7]`. -/
def decodeI4 (nib : BitVec 4) : Int :=
  nib.toInt

theorem decodeI4_in_range (nib : BitVec 4) :
    -8 ≤ decodeI4 nib ∧ decodeI4 nib ≤ 7 := by
  unfold decodeI4
  have hLt := nib.isLt
  unfold BitVec.toInt
  omega

theorem decode_encode_i4 (q : Int) (hLo : -8 ≤ q) (hHi : q ≤ 7) :
    decodeI4 (encodeI4 q) = q := by
  unfold decodeI4 encodeI4
  rw [BitVec.toInt_ofInt]
  exact Int.bmod_eq_of_le (by omega) (by omega)

theorem encode_decode_i4 (nib : BitVec 4) :
    encodeI4 (decodeI4 nib) = nib := by
  unfold encodeI4 decodeI4
  exact BitVec.ofInt_toInt

/-- Explicit verification of canonical two's-complement boundary values `-8, -1, 0, +7`. -/
theorem i4_boundary_codes :
    encodeI4 (-8) = 0x8#4 ∧ decodeI4 0x8#4 = -8 ∧
    encodeI4 (-1) = 0xF#4 ∧ decodeI4 0xF#4 = -1 ∧
    encodeI4 0    = 0x0#4 ∧ decodeI4 0x0#4 = 0  ∧
    encodeI4 7    = 0x7#4 ∧ decodeI4 0x7#4 = 7 := by
  decide

/-- Pack 8 little-endian 4-bit nibbles into one `BitVec 32` word (`W4A4` / `HI4`). -/
def pack8I4 (n0 n1 n2 n3 n4 n5 n6 n7 : BitVec 4) : BitVec 32 :=
  n0.zeroExtend 32 |||
  (n1.zeroExtend 32 <<< 4) |||
  (n2.zeroExtend 32 <<< 8) |||
  (n3.zeroExtend 32 <<< 12) |||
  (n4.zeroExtend 32 <<< 16) |||
  (n5.zeroExtend 32 <<< 20) |||
  (n6.zeroExtend 32 <<< 24) |||
  (n7.zeroExtend 32 <<< 28)

/-- Unpack nibble `i ∈ [0, 8)` from a `BitVec 32` word. -/
def unpackI4 (w : BitVec 32) (i : Nat) : BitVec 4 :=
  (w >>> (i * 4)).truncate 4

/-- Helper: `getLsbD` of a zero-extended `BitVec 4` at bit `k ≥ 4` is `false`. -/
private theorem bv4_zext_getLsbD_ge (n : BitVec 4) (k : Nat) (hk : 4 ≤ k) :
    (n.zeroExtend 32).getLsbD k = false := by
  have h : (n.zeroExtend 32).getLsbD k = (n.setWidth 32).getLsbD k := rfl
  rw [h, BitVec.getLsbD_setWidth]
  have hGe : n.getLsbD k = false := BitVec.getLsbD_of_ge n k hk
  simp [hGe]

private theorem bv4_zext_getLsbD_lt (n : BitVec 4) (k : Nat) (hk : k < 4) :
    (n.zeroExtend 32).getLsbD k = n.getLsbD k := by
  have h : (n.zeroExtend 32).getLsbD k = (n.setWidth 32).getLsbD k := rfl
  rw [h, BitVec.getLsbD_setWidth]
  simp [show k < 32 by omega]

/-- Bit-level lemma: extracting a single nibble bit from `pack8I4` matches the source nibble. -/
private theorem pack8I4_getLsbD_bit (n0 n1 n2 n3 n4 n5 n6 n7 : BitVec 4)
    (idx : Nat) (hIdx : idx < 32) :
    (pack8I4 n0 n1 n2 n3 n4 n5 n6 n7).getLsbD idx =
      match idx / 4 with
      | 0 => n0.getLsbD (idx % 4)
      | 1 => n1.getLsbD (idx % 4)
      | 2 => n2.getLsbD (idx % 4)
      | 3 => n3.getLsbD (idx % 4)
      | 4 => n4.getLsbD (idx % 4)
      | 5 => n5.getLsbD (idx % 4)
      | 6 => n6.getLsbD (idx % 4)
      | _ => n7.getLsbD (idx % 4) := by
  unfold pack8I4
  simp only [BitVec.getLsbD_or, BitVec.getLsbD_shiftLeft, hIdx, decide_true, Bool.true_and]
  have hCases : idx / 4 = 0 ∨ idx / 4 = 1 ∨ idx / 4 = 2 ∨ idx / 4 = 3 ∨
                idx / 4 = 4 ∨ idx / 4 = 5 ∨ idx / 4 = 6 ∨ idx / 4 = 7 := by omega
  rcases hCases with h | h | h | h | h | h | h | h
  · rw [h, bv4_zext_getLsbD_lt n0 idx (by omega),
        show idx % 4 = idx by omega]
    simp [show idx < 4 by omega, show idx < 8 by omega, show idx < 12 by omega,
          show idx < 16 by omega, show idx < 20 by omega, show idx < 24 by omega,
          show idx < 28 by omega]
  · rw [h, bv4_zext_getLsbD_ge n0 idx (by omega),
        bv4_zext_getLsbD_lt n1 (idx - 4) (by omega),
        show idx - 4 = idx % 4 by omega]
    simp [show ¬ (idx < 4) by omega, show idx < 8 by omega, show idx < 12 by omega,
          show idx < 16 by omega, show idx < 20 by omega, show idx < 24 by omega,
          show idx < 28 by omega]
  · rw [h, bv4_zext_getLsbD_ge n0 idx (by omega),
        bv4_zext_getLsbD_ge n1 (idx - 4) (by omega),
        bv4_zext_getLsbD_lt n2 (idx - 8) (by omega),
        show idx - 8 = idx % 4 by omega]
    simp [show ¬ (idx < 4) by omega, show ¬ (idx < 8) by omega, show idx < 12 by omega,
          show idx < 16 by omega, show idx < 20 by omega, show idx < 24 by omega,
          show idx < 28 by omega]
  · rw [h, bv4_zext_getLsbD_ge n0 idx (by omega),
        bv4_zext_getLsbD_ge n1 (idx - 4) (by omega),
        bv4_zext_getLsbD_ge n2 (idx - 8) (by omega),
        bv4_zext_getLsbD_lt n3 (idx - 12) (by omega),
        show idx - 12 = idx % 4 by omega]
    simp [show ¬ (idx < 4) by omega, show ¬ (idx < 8) by omega, show ¬ (idx < 12) by omega,
          show idx < 16 by omega, show idx < 20 by omega, show idx < 24 by omega,
          show idx < 28 by omega]
  · rw [h, bv4_zext_getLsbD_ge n0 idx (by omega),
        bv4_zext_getLsbD_ge n1 (idx - 4) (by omega),
        bv4_zext_getLsbD_ge n2 (idx - 8) (by omega),
        bv4_zext_getLsbD_ge n3 (idx - 12) (by omega),
        bv4_zext_getLsbD_lt n4 (idx - 16) (by omega),
        show idx - 16 = idx % 4 by omega]
    simp [show ¬ (idx < 4) by omega, show ¬ (idx < 8) by omega, show ¬ (idx < 12) by omega,
          show ¬ (idx < 16) by omega, show idx < 20 by omega, show idx < 24 by omega,
          show idx < 28 by omega]
  · rw [h, bv4_zext_getLsbD_ge n0 idx (by omega),
        bv4_zext_getLsbD_ge n1 (idx - 4) (by omega),
        bv4_zext_getLsbD_ge n2 (idx - 8) (by omega),
        bv4_zext_getLsbD_ge n3 (idx - 12) (by omega),
        bv4_zext_getLsbD_ge n4 (idx - 16) (by omega),
        bv4_zext_getLsbD_lt n5 (idx - 20) (by omega),
        show idx - 20 = idx % 4 by omega]
    simp [show ¬ (idx < 4) by omega, show ¬ (idx < 8) by omega, show ¬ (idx < 12) by omega,
          show ¬ (idx < 16) by omega, show ¬ (idx < 20) by omega, show idx < 24 by omega,
          show idx < 28 by omega]
  · rw [h, bv4_zext_getLsbD_ge n0 idx (by omega),
        bv4_zext_getLsbD_ge n1 (idx - 4) (by omega),
        bv4_zext_getLsbD_ge n2 (idx - 8) (by omega),
        bv4_zext_getLsbD_ge n3 (idx - 12) (by omega),
        bv4_zext_getLsbD_ge n4 (idx - 16) (by omega),
        bv4_zext_getLsbD_ge n5 (idx - 20) (by omega),
        bv4_zext_getLsbD_lt n6 (idx - 24) (by omega),
        show idx - 24 = idx % 4 by omega]
    simp [show ¬ (idx < 4) by omega, show ¬ (idx < 8) by omega, show ¬ (idx < 12) by omega,
          show ¬ (idx < 16) by omega, show ¬ (idx < 20) by omega, show ¬ (idx < 24) by omega,
          show idx < 28 by omega]
  · rw [h, bv4_zext_getLsbD_ge n0 idx (by omega),
        bv4_zext_getLsbD_ge n1 (idx - 4) (by omega),
        bv4_zext_getLsbD_ge n2 (idx - 8) (by omega),
        bv4_zext_getLsbD_ge n3 (idx - 12) (by omega),
        bv4_zext_getLsbD_ge n4 (idx - 16) (by omega),
        bv4_zext_getLsbD_ge n5 (idx - 20) (by omega),
        bv4_zext_getLsbD_ge n6 (idx - 24) (by omega),
        bv4_zext_getLsbD_lt n7 (idx - 28) (by omega),
        show idx - 28 = idx % 4 by omega]
    simp [show ¬ (idx < 4) by omega, show ¬ (idx < 8) by omega, show ¬ (idx < 12) by omega,
          show ¬ (idx < 16) by omega, show ¬ (idx < 20) by omega, show ¬ (idx < 24) by omega,
          show ¬ (idx < 28) by omega]

private theorem unpackI4_getLsbD (w : BitVec 32) (i b : Nat) (hb : b < 4) :
    (unpackI4 w i).getLsbD b = w.getLsbD (i * 4 + b) := by
  have h : (unpackI4 w i).getLsbD b = ((w >>> (i * 4)).setWidth 4).getLsbD b := rfl
  rw [h, BitVec.getLsbD_setWidth]
  simp [hb, BitVec.getLsbD_ushiftRight]

/-- Exact left-inverse: unpacking all 8 nibbles after `pack8I4` recovers each original nibble. -/
theorem pack8_unpack8_roundtrip (n0 n1 n2 n3 n4 n5 n6 n7 : BitVec 4) :
    let w := pack8I4 n0 n1 n2 n3 n4 n5 n6 n7
    unpackI4 w 0 = n0 ∧ unpackI4 w 1 = n1 ∧ unpackI4 w 2 = n2 ∧ unpackI4 w 3 = n3 ∧
    unpackI4 w 4 = n4 ∧ unpackI4 w 5 = n5 ∧ unpackI4 w 6 = n6 ∧ unpackI4 w 7 = n7 := by
  dsimp only
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · apply BitVec.eq_of_getLsbD_eq; intro b hb
    rw [unpackI4_getLsbD _ 0 b hb, pack8I4_getLsbD_bit _ _ _ _ _ _ _ _ _ (by omega)]
    simp [show b / 4 = 0 by omega, show b % 4 = b by omega]
  · apply BitVec.eq_of_getLsbD_eq; intro b hb
    rw [unpackI4_getLsbD _ 1 b hb, pack8I4_getLsbD_bit _ _ _ _ _ _ _ _ _ (by omega)]
    simp [show (1 * 4 + b) / 4 = 1 by omega, show (1 * 4 + b) % 4 = b by omega]
  · apply BitVec.eq_of_getLsbD_eq; intro b hb
    rw [unpackI4_getLsbD _ 2 b hb, pack8I4_getLsbD_bit _ _ _ _ _ _ _ _ _ (by omega)]
    simp [show (2 * 4 + b) / 4 = 2 by omega, show (2 * 4 + b) % 4 = b by omega]
  · apply BitVec.eq_of_getLsbD_eq; intro b hb
    rw [unpackI4_getLsbD _ 3 b hb, pack8I4_getLsbD_bit _ _ _ _ _ _ _ _ _ (by omega)]
    simp [show (3 * 4 + b) / 4 = 3 by omega, show (3 * 4 + b) % 4 = b by omega]
  · apply BitVec.eq_of_getLsbD_eq; intro b hb
    rw [unpackI4_getLsbD _ 4 b hb, pack8I4_getLsbD_bit _ _ _ _ _ _ _ _ _ (by omega)]
    simp [show (4 * 4 + b) / 4 = 4 by omega, show (4 * 4 + b) % 4 = b by omega]
  · apply BitVec.eq_of_getLsbD_eq; intro b hb
    rw [unpackI4_getLsbD _ 5 b hb, pack8I4_getLsbD_bit _ _ _ _ _ _ _ _ _ (by omega)]
    simp [show (5 * 4 + b) / 4 = 5 by omega, show (5 * 4 + b) % 4 = b by omega]
  · apply BitVec.eq_of_getLsbD_eq; intro b hb
    rw [unpackI4_getLsbD _ 6 b hb, pack8I4_getLsbD_bit _ _ _ _ _ _ _ _ _ (by omega)]
    simp [show (6 * 4 + b) / 4 = 6 by omega, show (6 * 4 + b) % 4 = b by omega]
  · apply BitVec.eq_of_getLsbD_eq; intro b hb
    rw [unpackI4_getLsbD _ 7 b hb, pack8I4_getLsbD_bit _ _ _ _ _ _ _ _ _ (by omega)]
    simp [show (7 * 4 + b) / 4 = 7 by omega, show (7 * 4 + b) % 4 = b by omega]

/-- Exact right-inverse: packing the 8 unpacked nibbles recovers any arbitrary `BitVec 32`. -/
theorem unpack8_pack8_roundtrip (w : BitVec 32) :
    pack8I4 (unpackI4 w 0) (unpackI4 w 1) (unpackI4 w 2) (unpackI4 w 3)
            (unpackI4 w 4) (unpackI4 w 5) (unpackI4 w 6) (unpackI4 w 7) = w := by
  apply BitVec.eq_of_getLsbD_eq
  intro idx hIdx
  rw [pack8I4_getLsbD_bit _ _ _ _ _ _ _ _ idx hIdx]
  have hMod : idx % 4 < 4 := Nat.mod_lt idx (by decide)
  have hDiv : idx / 4 < 8 := by omega
  have hCases : idx / 4 = 0 ∨ idx / 4 = 1 ∨ idx / 4 = 2 ∨ idx / 4 = 3 ∨
                idx / 4 = 4 ∨ idx / 4 = 5 ∨ idx / 4 = 6 ∨ idx / 4 = 7 := by omega
  rcases hCases with h | h | h | h | h | h | h | h
  · rw [h, unpackI4_getLsbD w 0 (idx % 4) hMod, show 0 * 4 + idx % 4 = idx by omega]; rfl
  · rw [h, unpackI4_getLsbD w 1 (idx % 4) hMod, show 1 * 4 + idx % 4 = idx by omega]; rfl
  · rw [h, unpackI4_getLsbD w 2 (idx % 4) hMod, show 2 * 4 + idx % 4 = idx by omega]; rfl
  · rw [h, unpackI4_getLsbD w 3 (idx % 4) hMod, show 3 * 4 + idx % 4 = idx by omega]; rfl
  · rw [h, unpackI4_getLsbD w 4 (idx % 4) hMod, show 4 * 4 + idx % 4 = idx by omega]; rfl
  · rw [h, unpackI4_getLsbD w 5 (idx % 4) hMod, show 5 * 4 + idx % 4 = idx by omega]; rfl
  · rw [h, unpackI4_getLsbD w 6 (idx % 4) hMod, show 6 * 4 + idx % 4 = idx by omega]; rfl
  · rw [h, unpackI4_getLsbD w 7 (idx % 4) hMod, show 7 * 4 + idx % 4 = idx by omega]; rfl

/-- End-to-end signed integer pack/unpack round-trip over all 8 lanes in `[-8, 7]`. -/
theorem pack8_unpack8_int_roundtrip (q0 q1 q2 q3 q4 q5 q6 q7 : Int)
    (h0 : -8 ≤ q0 ∧ q0 ≤ 7) (h1 : -8 ≤ q1 ∧ q1 ≤ 7)
    (h2 : -8 ≤ q2 ∧ q2 ≤ 7) (h3 : -8 ≤ q3 ∧ q3 ≤ 7)
    (h4 : -8 ≤ q4 ∧ q4 ≤ 7) (h5 : -8 ≤ q5 ∧ q5 ≤ 7)
    (h6 : -8 ≤ q6 ∧ q6 ≤ 7) (h7 : -8 ≤ q7 ∧ q7 ≤ 7) :
    let w := pack8I4 (encodeI4 q0) (encodeI4 q1) (encodeI4 q2) (encodeI4 q3)
                     (encodeI4 q4) (encodeI4 q5) (encodeI4 q6) (encodeI4 q7)
    decodeI4 (unpackI4 w 0) = q0 ∧ decodeI4 (unpackI4 w 1) = q1 ∧
    decodeI4 (unpackI4 w 2) = q2 ∧ decodeI4 (unpackI4 w 3) = q3 ∧
    decodeI4 (unpackI4 w 4) = q4 ∧ decodeI4 (unpackI4 w 5) = q5 ∧
    decodeI4 (unpackI4 w 6) = q6 ∧ decodeI4 (unpackI4 w 7) = q7 := by
  dsimp only
  have ⟨u0, u1, u2, u3, u4, u5, u6, u7⟩ :=
    pack8_unpack8_roundtrip (encodeI4 q0) (encodeI4 q1) (encodeI4 q2) (encodeI4 q3)
                            (encodeI4 q4) (encodeI4 q5) (encodeI4 q6) (encodeI4 q7)
  rw [u0, u1, u2, u3, u4, u5, u6, u7]
  exact ⟨decode_encode_i4 q0 h0.1 h0.2, decode_encode_i4 q1 h1.1 h1.2,
         decode_encode_i4 q2 h2.1 h2.2, decode_encode_i4 q3 h3.1 h3.2,
         decode_encode_i4 q4 h4.1 h4.2, decode_encode_i4 q5 h5.1 h5.2,
         decode_encode_i4 q6 h6.1 h6.2, decode_encode_i4 q7 h7.1 h7.2⟩

/-! ## 4. Parameterized `W4A4` LDS Tile Addressing (`WPAD=17` Active & `WPAD=20` Aligned) -/

/-- Conservative 32 KiB LDS budget check. -/
def lds32KiBBytes : Nat := 32768

/-- Number of rows per `16×16` WMMA LDS tile. -/
def w4a4TileRows : Nat := 16

/-- Number of tiles in the 16-tile staging budget comparison. -/
def w4a4NumTiles : Nat := 16

/-- Parameterized linear word offset inside one `rows × wpad` LDS tile: `row * wpad + word`. -/
def w4a4LdsIdx (wpad row word : Nat) : Nat :=
  row * wpad + word

/-- Words per `rows × wpad` LDS tile. -/
def w4a4LdsTileWords (rows wpad : Nat) : Nat :=
  rows * wpad

/-- Bytes per `rows × wpad` LDS tile (`uint32_t`). -/
def w4a4LdsTileBytes (rows wpad : Nat) : Nat :=
  rows * wpad * 4

/-- Parameterized multi-tile word offset across tiles of `rows × wpad` words. -/
def w4a4LdsTiledIdx (rows wpad tile row word : Nat) : Nat :=
  tile * (rows * wpad) + w4a4LdsIdx wpad row word

theorem w4a4_lds_idx_in_bounds {rows wpad row word : Nat}
    (hRow : row < rows) (hWord : word < wpad) :
    w4a4LdsIdx wpad row word < w4a4LdsTileWords rows wpad := by
  unfold w4a4LdsIdx w4a4LdsTileWords
  have hStep : (row + 1) * wpad ≤ rows * wpad := Nat.mul_le_mul_right wpad hRow
  rw [Nat.add_mul, Nat.one_mul] at hStep
  omega

theorem w4a4_lds_idx_injective {wpad row1 row2 word1 word2 : Nat}
    (hWord1 : word1 < wpad) (hWord2 : word2 < wpad)
    (hEq : w4a4LdsIdx wpad row1 word1 = w4a4LdsIdx wpad row2 word2) :
    row1 = row2 ∧ word1 = word2 := by
  unfold w4a4LdsIdx at hEq
  have hWord : word1 = word2 := by
    have hm := congrArg (· % wpad) hEq
    simpa [Nat.add_mod, Nat.mul_mod_left, Nat.mod_eq_of_lt hWord1, Nat.mod_eq_of_lt hWord2] using hm
  subst hWord
  have hPos : 0 < wpad := Nat.lt_of_le_of_lt (Nat.zero_le _) hWord1
  have hRow : row1 = row2 :=
    Nat.eq_of_mul_eq_mul_right hPos (Nat.add_right_cancel hEq)
  exact ⟨hRow, rfl⟩

theorem w4a4_lds_tiled_idx_in_bounds {numTiles rows wpad tile row word : Nat}
    (hTile : tile < numTiles) (hRow : row < rows) (hWord : word < wpad) :
    w4a4LdsTiledIdx rows wpad tile row word < numTiles * w4a4LdsTileWords rows wpad ∧
    w4a4LdsTiledIdx rows wpad tile row word * 4 < numTiles * w4a4LdsTileBytes rows wpad := by
  unfold w4a4LdsTiledIdx w4a4LdsTileBytes
  have hIn : w4a4LdsIdx wpad row word < rows * wpad := w4a4_lds_idx_in_bounds hRow hWord
  unfold w4a4LdsTileWords
  have hStep : (tile + 1) * (rows * wpad) ≤ numTiles * (rows * wpad) :=
    Nat.mul_le_mul_right (rows * wpad) hTile
  rw [Nat.add_mul, Nat.one_mul] at hStep
  have hWordLt : tile * (rows * wpad) + w4a4LdsIdx wpad row word < numTiles * (rows * wpad) := by
    omega
  have hByteLt : (tile * (rows * wpad) + w4a4LdsIdx wpad row word) * 4 <
      numTiles * (rows * wpad * 4) := by
    rw [← Nat.mul_assoc numTiles (rows * wpad) 4]
    omega
  exact ⟨hWordLt, hByteLt⟩

theorem w4a4_lds_tiled_idx_injective {rows wpad tile1 tile2 row1 row2 word1 word2 : Nat}
    (hRow1 : row1 < rows) (hRow2 : row2 < rows)
    (hWord1 : word1 < wpad) (hWord2 : word2 < wpad)
    (hEq : w4a4LdsTiledIdx rows wpad tile1 row1 word1 = w4a4LdsTiledIdx rows wpad tile2 row2 word2) :
    tile1 = tile2 ∧ row1 = row2 ∧ word1 = word2 := by
  have hIn1 : w4a4LdsIdx wpad row1 word1 < rows * wpad := w4a4_lds_idx_in_bounds hRow1 hWord1
  have hIn2 : w4a4LdsIdx wpad row2 word2 < rows * wpad := w4a4_lds_idx_in_bounds hRow2 hWord2
  unfold w4a4LdsTiledIdx at hEq
  have hIdxEq : w4a4LdsIdx wpad row1 word1 = w4a4LdsIdx wpad row2 word2 := by
    have hm := congrArg (· % (rows * wpad)) hEq
    simpa [Nat.add_mod, Nat.mul_mod_left, Nat.mod_eq_of_lt hIn1, Nat.mod_eq_of_lt hIn2] using hm
  have hTilePos : 0 < rows * wpad := Nat.lt_of_le_of_lt (Nat.zero_le _) hIn1
  have hTileEq : tile1 = tile2 :=
    Nat.eq_of_mul_eq_mul_right hTilePos (Nat.add_right_cancel (hIdxEq ▸ hEq))
  have ⟨hRowEq, hWordEq⟩ := w4a4_lds_idx_injective hWord1 hWord2 hIdxEq
  exact ⟨hTileEq, hRowEq, hWordEq⟩

/-- Any odd LDS row stride (`wpad % 2 = 1`) is 32-bank conflict-free across distinct rows `< 32`. -/
theorem w4a4_lds_odd_stride_bank_conflict_free {wpad row1 row2 col : Nat}
    (hOdd : wpad % 2 = 1)
    (hr1 : row1 < 32) (hr2 : row2 < 32) (hNe : row1 ≠ row2) :
    w4a4LdsIdx wpad row1 col % 32 ≠ w4a4LdsIdx wpad row2 col % 32 := by
  unfold w4a4LdsIdx
  intro hEq
  have hHelper : ∀ a b : Nat, a < b → b - a < 32 →
      (a * wpad + col) % 32 = (b * wpad + col) % 32 → False := by
    intro a b hLt hDiff hMod
    have hDvd : 32 ∣ (b - a) * wpad := by
      have hSub : b * wpad + col - (a * wpad + col) = (b - a) * wpad := by
        rw [Nat.sub_mul]
        omega
      have hModEq : (b * wpad + col) % 32 = (a * wpad + col) % 32 := hMod.symm
      have hDivA := Nat.div_add_mod (a * wpad + col) 32
      have hDivB := Nat.div_add_mod (b * wpad + col) 32
      refine ⟨(b * wpad + col) / 32 - (a * wpad + col) / 32, ?_⟩
      rw [Nat.mul_sub_left_distrib]
      omega
    have hTwoPow : ∀ (k d : Nat), (2 ^ k) ∣ d * wpad → (2 ^ k) ∣ d := by
      intro k
      induction k with
      | zero => intro d _; exact Nat.one_dvd d
      | succ k ih =>
        intro d hd
        have hEvenProd : 2 ∣ d * wpad :=
          Nat.dvd_trans ⟨2 ^ k, by rw [Nat.pow_succ, Nat.mul_comm]⟩ hd
        have hEvenD : 2 ∣ d := by
          have := congrArg (· % 2) (Classical.choose_spec hEvenProd)
          have hdMod : d % 2 = 0 := by
            rw [Nat.mul_mod, hOdd, Nat.mul_one, Nat.mod_mod] at this
            omega
          exact Nat.dvd_of_mod_eq_zero hdMod
        obtain ⟨d', rfl⟩ := hEvenD
        have hd' : (2 ^ k) ∣ d' * wpad := by
          obtain ⟨q, hq⟩ := hd
          refine ⟨q, ?_⟩
          have : 2 * (d' * wpad) = 2 * (2 ^ k * q) := by
            have h1 : (2 * d') * wpad = 2 * (d' * wpad) := Nat.mul_assoc 2 d' wpad
            have h2 : 2 ^ (k + 1) * q = 2 * (2 ^ k * q) := by
              rw [Nat.pow_succ, Nat.mul_comm (2 ^ k) 2, Nat.mul_assoc]
            rw [← h1, ← h2]
            exact hq
          exact Nat.eq_of_mul_eq_mul_left (by decide) this
        obtain ⟨r, hr⟩ := ih d' hd'
        exact ⟨r, by rw [hr, Nat.pow_succ, Nat.mul_comm (2 ^ k) 2, Nat.mul_assoc]⟩
    have hDvdDiff : 32 ∣ (b - a) := by
      have h5 : 2 ^ 5 = 32 := by decide
      rw [← h5] at hDvd ⊢
      exact hTwoPow 5 (b - a) hDvd
    have hLe : 32 ≤ b - a := Nat.le_of_dvd (by omega) hDvdDiff
    omega
  rcases Nat.lt_trichotomy row1 row2 with hLt | hE | hGt
  · exact hHelper row1 row2 hLt (by omega) hEq
  · exact hNe hE
  · exact hHelper row2 row1 hGt (by omega) hEq.symm

/-- Whenever `wpad` is a multiple of 4 words, every row byte offset is 16-byte aligned. -/
theorem w4a4_lds_mult4_row_aligned16 {wpad : Nat} (hMul4 : wpad % 4 = 0) (row : Nat) :
    (row * (wpad * 4)) % 16 = 0 := by
  have h16 : (wpad * 4) % 16 = 0 := by omega
  rw [Nat.mul_mod, h16, Nat.mul_zero, Nat.zero_mod]

/-! ### 4a. Active `WPAD = 17` Layout (`kernels/hip/quant/w4a4_prefill.hip` on `origin/main`) -/

/-- Active padded row stride in `uint32_t` words (`16` payload words + `1` padding word = `68 B`). -/
def wpad17 : Nat := 17

def wpad17TileWords : Nat := w4a4LdsTileWords w4a4TileRows wpad17
def wpad17TileBytes : Nat := w4a4LdsTileBytes w4a4TileRows wpad17
def wpad17TotalBytes : Nat := w4a4NumTiles * wpad17TileBytes
def wpad17Idx (row word : Nat) : Nat := w4a4LdsIdx wpad17 row word
def wpad17TiledIdx (tile row word : Nat) : Nat := w4a4LdsTiledIdx w4a4TileRows wpad17 tile row word

theorem wpad17_tile_constants :
    wpad17TileWords = 272 ∧
    wpad17TileBytes = 1088 ∧
    wpad17TotalBytes = 17408 ∧
    wpad17TotalBytes ≤ lds32KiBBytes := by
  decide

theorem wpad17_idx_in_bounds {row word : Nat}
    (hRow : row < w4a4TileRows) (hWord : word < wpad17) :
    wpad17Idx row word < wpad17TileWords :=
  w4a4_lds_idx_in_bounds hRow hWord

theorem wpad17_idx_injective {row1 row2 word1 word2 : Nat}
    (hWord1 : word1 < wpad17) (hWord2 : word2 < wpad17)
    (hEq : wpad17Idx row1 word1 = wpad17Idx row2 word2) :
    row1 = row2 ∧ word1 = word2 :=
  w4a4_lds_idx_injective hWord1 hWord2 hEq

/-- Active `WPAD = 17` odd stride is 32-bank conflict-free across all 16 rows of a tile. -/
theorem wpad17_bank_conflict_free {row1 row2 col : Nat}
    (hr1 : row1 < w4a4TileRows) (hr2 : row2 < w4a4TileRows) (hNe : row1 ≠ row2) :
    wpad17Idx row1 col % 32 ≠ wpad17Idx row2 col % 32 :=
  w4a4_lds_odd_stride_bank_conflict_free (by decide) (by unfold w4a4TileRows at hr1; omega)
    (by unfold w4a4TileRows at hr2; omega) hNe

theorem wpad17_tiled_idx_in_bounds {tile row word : Nat}
    (hTile : tile < w4a4NumTiles) (hRow : row < w4a4TileRows) (hWord : word < wpad17) :
    wpad17TiledIdx tile row word < w4a4NumTiles * wpad17TileWords ∧
    wpad17TiledIdx tile row word * 4 < wpad17TotalBytes :=
  w4a4_lds_tiled_idx_in_bounds hTile hRow hWord

theorem wpad17_tiled_idx_injective {tile1 tile2 row1 row2 word1 word2 : Nat}
    (hRow1 : row1 < w4a4TileRows) (hRow2 : row2 < w4a4TileRows)
    (hWord1 : word1 < wpad17) (hWord2 : word2 < wpad17)
    (hEq : wpad17TiledIdx tile1 row1 word1 = wpad17TiledIdx tile2 row2 word2) :
    tile1 = tile2 ∧ row1 = row2 ∧ word1 = word2 :=
  w4a4_lds_tiled_idx_injective hRow1 hRow2 hWord1 hWord2 hEq

/-! ### 4b. Active RDNA3 `WPAD = 20` 16B-Aligned Layout (`#388`, `ds_load_b128`) -/

/-- Padded row stride in `uint32_t` words (`16` payload words + `4` padding words = `80 B`). -/
def wpad20 : Nat := 20

/-- Rows per `16×16` WMMA LDS tile. -/
def wpad20TileRows : Nat := w4a4TileRows

/-- Words per LDS tile: `16 * 20 = 320` (`uint32_t`). -/
def wpad20TileWords : Nat := w4a4LdsTileWords w4a4TileRows wpad20

/-- Bytes per LDS tile: `320 * 4 = 1,280 B`. -/
def wpad20TileBytes : Nat := w4a4LdsTileBytes w4a4TileRows wpad20

/-- Number of tiles resident in the `20,480 B` staging layout. -/
def wpad20NumTiles : Nat := w4a4NumTiles

/-- Total bytes for 16 tiles: `16 * 1,280 = 20,480 B`. -/
def wpad20TotalBytes : Nat := w4a4NumTiles * wpad20TileBytes

/-- Linear word offset inside one `16×20` padded LDS tile: `row * 20 + word`. -/
def wpad20Idx (row word : Nat) : Nat := w4a4LdsIdx wpad20 row word

/-- Multi-tile word offset across 16 tiles. -/
def wpad20TiledIdx (tile row word : Nat) : Nat := w4a4LdsTiledIdx w4a4TileRows wpad20 tile row word

theorem wpad20_tile_constants :
    wpad20TileWords = 320 ∧
    wpad20TileBytes = 1280 ∧
    wpad20TotalBytes = 20480 ∧
    wpad20TotalBytes ≤ lds32KiBBytes := by
  decide

theorem wpad20_idx_in_bounds {row word : Nat}
    (hRow : row < wpad20TileRows) (hWord : word < wpad20) :
    wpad20Idx row word < wpad20TileWords :=
  w4a4_lds_idx_in_bounds hRow hWord

theorem wpad20_idx_injective {row1 row2 word1 word2 : Nat}
    (hWord1 : word1 < wpad20) (hWord2 : word2 < wpad20)
    (hEq : wpad20Idx row1 word1 = wpad20Idx row2 word2) :
    row1 = row2 ∧ word1 = word2 :=
  w4a4_lds_idx_injective hWord1 hWord2 hEq

/-- Every padded row starts on a 16-byte boundary: `(row * 80) % 16 = 0`. -/
theorem wpad20_row_aligned16 (row : Nat) :
    (row * (wpad20 * 4)) % 16 = 0 :=
  w4a4_lds_mult4_row_aligned16 (by decide) row

/-- Every multi-tile address `(tile, row, word)` is bounded `< 5,120` words (`20,480 B`) and injective. -/
theorem wpad20_tiled_idx_in_bounds {tile row word : Nat}
    (hTile : tile < wpad20NumTiles)
    (hRow : row < wpad20TileRows)
    (hWord : word < wpad20) :
    wpad20TiledIdx tile row word < wpad20NumTiles * wpad20TileWords ∧
    wpad20TiledIdx tile row word * 4 < wpad20TotalBytes :=
  w4a4_lds_tiled_idx_in_bounds hTile hRow hWord

theorem wpad20_tiled_idx_injective {tile1 tile2 row1 row2 word1 word2 : Nat}
    (hRow1 : row1 < wpad20TileRows) (hRow2 : row2 < wpad20TileRows)
    (hWord1 : word1 < wpad20) (hWord2 : word2 < wpad20)
    (hEq : wpad20TiledIdx tile1 row1 word1 = wpad20TiledIdx tile2 row2 word2) :
    tile1 = tile2 ∧ row1 = row2 ∧ word1 = word2 :=
  w4a4_lds_tiled_idx_injective hRow1 hRow2 hWord1 hWord2 hEq

/-! ### 4c. `hix2_w4a4_gemm_64x128` Staging Address Ranges (`BM=64` `sa`, `BN=128` `sw`) -/

/-- Activation staging row count `BM = 64` (`sa[BM * APAD]` in `hix2_w4a4_gemm_64x128`). -/
def w4a4BM : Nat := 64

/-- Weight staging row count `BN = 128` (`sw[BN * WPAD]` in `hix2_w4a4_gemm_64x128`). -/
def w4a4BN : Nat := 128

/-- Parameterized staging bounds and injectivity for any `nRows × wpad` array (`sa` or `sw`). -/
theorem w4a4_staging_range_safe {nRows wpad row word : Nat}
    (hRow : row < nRows) (hWord : word < wpad) :
    w4a4LdsIdx wpad row word < w4a4LdsTileWords nRows wpad ∧
    w4a4LdsIdx wpad row word * 4 < w4a4LdsTileBytes nRows wpad := by
  have hW : w4a4LdsIdx wpad row word < w4a4LdsTileWords nRows wpad :=
    w4a4_lds_idx_in_bounds hRow hWord
  unfold w4a4LdsTileWords at hW
  unfold w4a4LdsTileWords w4a4LdsTileBytes
  exact ⟨hW, by omega⟩

theorem w4a4_staging_range_injective {wpad row1 row2 word1 word2 : Nat}
    (hWord1 : word1 < wpad) (hWord2 : word2 < wpad)
    (hEq : w4a4LdsIdx wpad row1 word1 = w4a4LdsIdx wpad row2 word2) :
    row1 = row2 ∧ word1 = word2 :=
  w4a4_lds_idx_injective hWord1 hWord2 hEq

/-- Active `WPAD = 17` staging sizes for `hix2_w4a4_gemm_64x128` (`BM=64`, `BN=128`). -/
theorem wpad17_staging_constants :
    w4a4LdsTileWords w4a4BM wpad17 = 1088 ∧
    w4a4LdsTileBytes w4a4BM wpad17 = 4352 ∧
    w4a4LdsTileWords w4a4BN wpad17 = 2176 ∧
    w4a4LdsTileBytes w4a4BN wpad17 = 8704 ∧
    w4a4LdsTileBytes w4a4BM wpad17 + w4a4LdsTileBytes w4a4BN wpad17 = 13056 ∧
    w4a4LdsTileBytes w4a4BM wpad17 + w4a4LdsTileBytes w4a4BN wpad17 ≤ lds32KiBBytes := by
  decide

/-- Active RDNA3 `WPAD = 20` staging sizes for `hix2_w4a4_gemm_64x128` (`BM=64`, `BN=128`). -/
theorem wpad20_staging_constants :
    w4a4LdsTileWords w4a4BM wpad20 = 1280 ∧
    w4a4LdsTileBytes w4a4BM wpad20 = 5120 ∧
    w4a4LdsTileWords w4a4BN wpad20 = 2560 ∧
    w4a4LdsTileBytes w4a4BN wpad20 = 10240 ∧
    w4a4LdsTileBytes w4a4BM wpad20 + w4a4LdsTileBytes w4a4BN wpad20 = 15360 ∧
    w4a4LdsTileBytes w4a4BM wpad20 + w4a4LdsTileBytes w4a4BN wpad20 ≤ lds32KiBBytes := by
  decide

/-- Bounds and injectivity for `sa[BM * WPAD]` and `sw[BN * WPAD]` across both `WPAD = 17` and `WPAD = 20`. -/
theorem wpad17_bm64_bn128_bounds {rowA wordA rowB wordB : Nat}
    (hrA : rowA < w4a4BM) (hwA : wordA < wpad17)
    (hrB : rowB < w4a4BN) (hwB : wordB < wpad17) :
    wpad17Idx rowA wordA < 1088 ∧ wpad17Idx rowA wordA * 4 < 4352 ∧
    wpad17Idx rowB wordB < 2176 ∧ wpad17Idx rowB wordB * 4 < 8704 := by
  have ⟨hA1, hA2⟩ := w4a4_staging_range_safe hrA hwA
  have ⟨hB1, hB2⟩ := w4a4_staging_range_safe hrB hwB
  exact ⟨hA1, hA2, hB1, hB2⟩

theorem wpad20_bm64_bn128_bounds {rowA wordA rowB wordB : Nat}
    (hrA : rowA < w4a4BM) (hwA : wordA < wpad20)
    (hrB : rowB < w4a4BN) (hwB : wordB < wpad20) :
    wpad20Idx rowA wordA < 1280 ∧ wpad20Idx rowA wordA * 4 < 5120 ∧
    wpad20Idx rowB wordB < 2560 ∧ wpad20Idx rowB wordB * 4 < 10240 := by
  have ⟨hA1, hA2⟩ := w4a4_staging_range_safe hrA hwA
  have ⟨hB1, hB2⟩ := w4a4_staging_range_safe hrB hwB
  exact ⟨hA1, hA2, hB1, hB2⟩

end Hix2Formal.CodecLayout
