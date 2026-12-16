/-!
# HIX2-KIR Unified GGML Kernel & Qwen4 GGUF Layout Invariants

Formalizes and proves the core memory-layout, algebraic, and kernel-scheduling invariants of the
unified HIX2-KIR GGML pipeline (`abi/common/hix2_quant_abi.h`, `src/loader/ggml_quant.zig`,
`src/model/qwen4/pack_gguf.zig`, `kernels/hip/common/hix2_kir_ggml.h`):
1. K-first `ROW_GROUP=64` plane layout (`[rg][kb][w][64]`): strict bounds, coordinate injectivity, and
   inter-row-group disjointness, plus 6-kind (`IQ4_NL`, `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`)
   block geometry & alignment invariants.
2. GDN V-head un-tiling bijection (`tileVHead` ↔ `untileVHead`) preserving bijective head order
   when unpacking `qwen4exp` GGUF tensors into grouped `[num_k_heads, num_v_per_k, ...]` order.
3. Exact algebraic equivalence of unsigned-offset + `x_sum` INT8 dot products (`Q4_K`/`Q5_K` min
   correction and `Q6_K` `-32` zero-point shift).
4. `x_lds[32][12]` shared-memory staging non-aliasing, capacity bound `< 1536` bytes, 16-byte
   row alignment, and `cta_sk4` 4-wave split-K partition disjointness & completeness.
-/

namespace Hix2Formal.KirGgml

/-! ## 1. K-First `ROW_GROUP=64` Plane Injectivity & 6-Kind Geometry -/

/-- Element offset inside a K-first `[gR][nKblks][wpb][64]` GGML weight plane. -/
def ggmlPlaneIdx (nKblks wpb rg kb w lane : Nat) : Nat :=
  ((rg * nKblks + kb) * wpb + w) * 64 + lane

theorem ggmlPlaneIdx_lt_total
    (gR nKblks wpb rg kb w lane : Nat)
    (hr : rg < gR) (hk : kb < nKblks) (hw : w < wpb) (hl : lane < 64) :
    ggmlPlaneIdx nKblks wpb rg kb w lane < ((gR * nKblks) * wpb) * 64 := by
  unfold ggmlPlaneIdx
  have h1 : rg * nKblks + kb < gR * nKblks := by
    have hle : (rg + 1) * nKblks ≤ gR * nKblks := Nat.mul_le_mul_right nKblks hr
    rw [Nat.add_mul, Nat.one_mul] at hle
    omega
  have h2 : (rg * nKblks + kb) * wpb + w < (gR * nKblks) * wpb := by
    have hle : (rg * nKblks + kb + 1) * wpb ≤ (gR * nKblks) * wpb :=
      Nat.mul_le_mul_right wpb h1
    rw [Nat.add_mul, Nat.one_mul] at hle
    omega
  have hle : ((rg * nKblks + kb) * wpb + w + 1) * 64 ≤ ((gR * nKblks) * wpb) * 64 :=
    Nat.mul_le_mul_right 64 h2
  rw [Nat.add_mul, Nat.one_mul] at hle
  omega

private theorem prod_add_inj {B a1 b1 a2 b2 : Nat}
    (hb1 : b1 < B) (hb2 : b2 < B)
    (h : a1 * B + b1 = a2 * B + b2) : a1 = a2 ∧ b1 = b2 := by
  have hB : 0 < B := by omega
  have hDiv : (a1 * B + b1) / B = (a2 * B + b2) / B := congrArg (· / B) h
  rw [Nat.add_comm (a1 * B), Nat.add_mul_div_right _ _ hB, Nat.div_eq_of_lt hb1, Nat.zero_add,
      Nat.add_comm (a2 * B), Nat.add_mul_div_right _ _ hB, Nat.div_eq_of_lt hb2, Nat.zero_add] at hDiv
  subst hDiv
  have hb : b1 = b2 := by omega
  exact ⟨rfl, hb⟩

theorem ggmlPlaneIdx_bijective
    (nKblks wpb rg1 kb1 w1 l1 rg2 kb2 w2 l2 : Nat)
    (hk1 : kb1 < nKblks) (hk2 : kb2 < nKblks)
    (hw1 : w1 < wpb) (hw2 : w2 < wpb)
    (hl1 : l1 < 64) (hl2 : l2 < 64)
    (hEq : ggmlPlaneIdx nKblks wpb rg1 kb1 w1 l1 =
           ggmlPlaneIdx nKblks wpb rg2 kb2 w2 l2) :
    rg1 = rg2 ∧ kb1 = kb2 ∧ w1 = w2 ∧ l1 = l2 := by
  unfold ggmlPlaneIdx at hEq
  obtain ⟨hQ1, hL⟩ := prod_add_inj hl1 hl2 hEq
  obtain ⟨hQ2, hW⟩ := prod_add_inj hw1 hw2 hQ1
  obtain ⟨hR, hK⟩ := prod_add_inj hk1 hk2 hQ2
  exact ⟨hR, hK, hW, hL⟩

theorem ggmlPlaneIdx_rg_disjoint
    (nKblks wpb rg1 kb1 w1 l1 rg2 kb2 w2 l2 : Nat)
    (hne : rg1 ≠ rg2)
    (hk1 : kb1 < nKblks) (hk2 : kb2 < nKblks)
    (hw1 : w1 < wpb) (hw2 : w2 < wpb)
    (hl1 : l1 < 64) (hl2 : l2 < 64) :
    ggmlPlaneIdx nKblks wpb rg1 kb1 w1 l1 ≠
    ggmlPlaneIdx nKblks wpb rg2 kb2 w2 l2 := by
  intro hEq
  obtain ⟨hR, _⟩ := ggmlPlaneIdx_bijective nKblks wpb rg1 kb1 w1 l1 rg2 kb2 w2 l2 hk1 hk2 hw1 hw2 hl1 hl2 hEq
  exact hne hR

inductive GgmlKind where
  | iq4_nl | iq4_xs | q4_k | q5_k | q6_k | q8_0
  deriving DecidableEq, Repr

def blkElems : GgmlKind → Nat
  | .iq4_nl | .q8_0 => 32
  | .iq4_xs | .q4_k | .q5_k | .q6_k => 256

def rawBlockBytes : GgmlKind → Nat
  | .iq4_nl => 18
  | .iq4_xs => 136
  | .q4_k => 144
  | .q5_k => 176
  | .q6_k => 210
  | .q8_0 => 34

def qsWordsPerBlk : GgmlKind → Nat
  | .iq4_nl => 4
  | .q8_0 => 8
  | .iq4_xs | .q4_k | .q5_k | .q6_k => 32

def dWordBytes : GgmlKind → Nat
  | .q4_k | .q5_k => 4
  | .iq4_nl | .iq4_xs | .q6_k | .q8_0 => 2

def scalesWordsPerBlk : GgmlKind → Nat
  | .iq4_nl | .q8_0 => 0
  | .iq4_xs => 2
  | .q4_k | .q5_k | .q6_k => 4

def auxWordsPerBlk : GgmlKind → Nat
  | .q5_k => 8
  | .q6_k => 16
  | .iq4_nl | .iq4_xs | .q4_k | .q8_0 => 0

def kindSpecValid (k : GgmlKind) : Bool :=
  (blkElems k % 32 == 0) &&
  (blkElems k == 32 || blkElems k == 256) &&
  (rawBlockBytes k > 0) &&
  (qsWordsPerBlk k > 0) &&
  (dWordBytes k == 2 || dWordBytes k == 4)

theorem ggmlKind_all_valid :
    (kindSpecValid .iq4_nl && kindSpecValid .iq4_xs && kindSpecValid .q4_k &&
     kindSpecValid .q5_k && kindSpecValid .q6_k && kindSpecValid .q8_0) = true := by
  decide

/-! ## 2. GDN V-Head Un-Tiling Bijection (`pack_gguf.zig`) -/

/-- Inverse of GGUF GDN tiling: maps tiled index `t` to grouped index `(t % hk) * vpk + t / hk`. -/
def tileVHead (hk vpk g : Nat) : Nat :=
  (g % vpk) * hk + (g / vpk)

def untileVHead (hk vpk t : Nat) : Nat :=
  (t % hk) * vpk + (t / hk)

theorem tileVHead_in_bounds (hk vpk g : Nat) (hg : g < hk * vpk) :
    tileVHead hk vpk g < hk * vpk := by
  unfold tileVHead
  have hhk : 0 < hk := by
    rcases Nat.eq_zero_or_pos hk with rfl | hp
    · simp at hg
    · exact hp
  have hvpk : 0 < vpk := by
    rcases Nat.eq_zero_or_pos vpk with rfl | hp
    · simp at hg
    · exact hp
  have hm : g % vpk < vpk := Nat.mod_lt g hvpk
  have hd : g / vpk < hk := Nat.div_lt_of_lt_mul (Nat.mul_comm vpk hk ▸ hg)
  have hle : (g % vpk + 1) * hk ≤ vpk * hk := Nat.mul_le_mul_right hk hm
  rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm vpk hk] at hle
  omega

theorem untileVHead_in_bounds (hk vpk t : Nat) (ht : t < hk * vpk) :
    untileVHead hk vpk t < hk * vpk := by
  unfold untileVHead
  have hhk : 0 < hk := by
    rcases Nat.eq_zero_or_pos hk with rfl | hp
    · simp at ht
    · exact hp
  have hvpk : 0 < vpk := by
    rcases Nat.eq_zero_or_pos vpk with rfl | hp
    · simp at ht
    · exact hp
  have hm : t % hk < hk := Nat.mod_lt t hhk
  have hd : t / hk < vpk := Nat.div_lt_of_lt_mul (Nat.mul_comm hk vpk ▸ ht)
  have hle : (t % hk + 1) * vpk ≤ hk * vpk := Nat.mul_le_mul_right vpk hm
  rw [Nat.add_mul, Nat.one_mul] at hle
  omega

theorem untile_tile_right_inv (hk vpk g : Nat) (hg : g < hk * vpk) :
    untileVHead hk vpk (tileVHead hk vpk g) = g := by
  have hhk : 0 < hk := by
    rcases Nat.eq_zero_or_pos hk with rfl | hp
    · simp at hg
    · exact hp
  have hvpk : 0 < vpk := by
    rcases Nat.eq_zero_or_pos vpk with rfl | hp
    · simp at hg
    · exact hp
  unfold untileVHead tileVHead
  have hd : g / vpk < hk := Nat.div_lt_of_lt_mul (Nat.mul_comm vpk hk ▸ hg)
  have hmod : ((g % vpk) * hk + g / vpk) % hk = g / vpk := by
    rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hd]
  have hdiv : ((g % vpk) * hk + g / vpk) / hk = g % vpk := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hhk, Nat.div_eq_of_lt hd, Nat.zero_add]
  rw [hmod, hdiv]
  have hdm := Nat.div_add_mod g vpk
  rw [Nat.mul_comm] at hdm
  exact hdm

theorem tile_untile_left_inv (hk vpk t : Nat) (ht : t < hk * vpk) :
    tileVHead hk vpk (untileVHead hk vpk t) = t :=
  untile_tile_right_inv vpk hk t (Nat.mul_comm hk vpk ▸ ht)

theorem untileVHead_bijective (hk vpk t1 t2 : Nat)
    (ht1 : t1 < hk * vpk) (ht2 : t2 < hk * vpk)
    (hEq : untileVHead hk vpk t1 = untileVHead hk vpk t2) : t1 = t2 := by
  have h1 := tile_untile_left_inv hk vpk t1 ht1
  have h2 := tile_untile_left_inv hk vpk t2 ht2
  rw [hEq] at h1
  exact h1.symm.trans h2

theorem qwen4_gdn_untile_dims :
    16 * 2 = 32 ∧ 128 % 32 = 0 ∧ 128 % 256 ≠ 0 := by
  decide

/-! ## 3. Unsigned-Offset `x_sum` Dot-Product Equivalence (`hix2_kir_ggml.h`) -/

def weightedQSum (dSc dMin : Int) : List (Int × Int) → Int
  | [] => 0
  | (q, x) :: rest => (q * dSc - dMin) * x + weightedQSum dSc dMin rest

def rawQDot : List (Int × Int) → Int
  | [] => 0
  | (q, x) :: rest => q * x + rawQDot rest

def sumX : List (Int × Int) → Int
  | [] => 0
  | (_, x) :: rest => x + sumX rest

/-- Exact `Q4_K`/`Q5_K` algebraic identity verifying unsigned nibble accumulation + `-dMin * sum_x`. -/
theorem q4k_q5k_xsum_dot_eq (dSc dMin : Int) (xs : List (Int × Int)) :
    weightedQSum dSc dMin xs = dSc * rawQDot xs - dMin * sumX xs := by
  induction xs with
  | nil => simp [weightedQSum, rawQDot, sumX]
  | cons p rest ih =>
    rcases p with ⟨q, x⟩
    simp only [weightedQSum, rawQDot, sumX, ih]
    rw [Int.sub_mul, Int.mul_add, Int.mul_add]
    have hmul : q * dSc * x = dSc * (q * x) := by
      rw [Int.mul_comm q dSc, Int.mul_assoc]
    omega

def shiftedDot (zp : Int) : List (Int × Int) → Int
  | [] => 0
  | (q, x) :: rest => (q - zp) * x + shiftedDot zp rest

private theorem shiftedDot_eq (zp : Int) (xs : List (Int × Int)) :
    shiftedDot zp xs = rawQDot xs - zp * sumX xs := by
  induction xs with
  | nil => simp [shiftedDot, rawQDot, sumX]
  | cons p rest ih =>
    rcases p with ⟨q, x⟩
    simp only [shiftedDot, rawQDot, sumX, ih]
    rw [Int.sub_mul, Int.mul_add]
    omega

/-- Exact `Q6_K` zero-point shift identity (`sc * (sum(q*x) - 32 * sum(x))`). -/
theorem q6k_xsum_dot_eq (sc zp : Int) (xs : List (Int × Int)) :
    sc * shiftedDot zp xs = sc * (rawQDot xs - zp * sumX xs) := by
  rw [shiftedDot_eq]

/-! ## 4. `x_lds[32][12]` Staging & `cta_sk4` Split-K Coverage (`hix2_kir_ggml.h`) -/

def xLdsOff (tm d : Nat) : Nat :=
  (tm * 12 + d) * 4

theorem xLdsOff_lt_cap (tm d : Nat) (htm : tm < 32) (hd : d < 12) :
    xLdsOff tm d < 32 * 12 * 4 := by
  unfold xLdsOff
  omega

theorem xLdsOff_bijective (tm1 d1 tm2 d2 : Nat)
    (hd1 : d1 < 12) (hd2 : d2 < 12)
    (hEq : xLdsOff tm1 d1 = xLdsOff tm2 d2) :
    tm1 = tm2 ∧ d1 = d2 := by
  unfold xLdsOff at hEq
  omega

theorem xLdsOff_row_aligned16 (tm : Nat) :
    xLdsOff tm 0 % 16 = 0 := by
  unfold xLdsOff
  omega

def sk4Wave (kb : Nat) : Nat := kb % 4
def sk4Step (kb : Nat) : Nat := kb / 4

theorem sk4_partition_covers (kb nKblks : Nat) (hkb : kb < nKblks) :
    sk4Wave kb < 4 ∧
    sk4Step kb * 4 + sk4Wave kb = kb ∧
    sk4Step kb * 4 + sk4Wave kb < nKblks := by
  unfold sk4Wave sk4Step
  have hm : kb % 4 < 4 := Nat.mod_lt kb (by decide)
  have hrec : kb / 4 * 4 + kb % 4 = kb := by
    have h := Nat.div_add_mod kb 4
    rw [Nat.mul_comm] at h
    exact h
  exact ⟨hm, hrec, hrec.symm ▸ hkb⟩

theorem sk4_partition_disjoint (w1 s1 w2 s2 : Nat)
    (hw1 : w1 < 4) (hw2 : w2 < 4)
    (hEq : s1 * 4 + w1 = s2 * 4 + w2) :
    s1 = s2 ∧ w1 = w2 :=
  prod_add_inj hw1 hw2 hEq

theorem ggmlTpKShard_aligned_all_kinds (k : GgmlKind) (kLo kSlice : Nat)
    (hLo : kLo % 256 = 0) (hSl : kSlice % 256 = 0) :
    kLo % blkElems k = 0 ∧ kSlice % blkElems k = 0 := by
  cases k <;> simp [blkElems] <;> omega

/-- Guarded GGML final stores (`col < outStride`) never alias across rows `pid1 ≠ pid2`. -/
theorem ggmlStoreGuard_disjoint (pid1 col1 pid2 col2 outStride : Nat)
    (h1 : col1 < outStride)
    (h2 : col2 < outStride)
    (hEq : pid1 * outStride + col1 = pid2 * outStride + col2) :
    pid1 = pid2 ∧ col1 = col2 :=
  prod_add_inj h1 h2 hEq

end Hix2Formal.KirGgml
