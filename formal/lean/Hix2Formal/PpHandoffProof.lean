/-!
# Pipeline-Parallel Handoff, Stage-DAG & Balanced `TP=N` Sharding Proofs

Formalizes and proves the multi-GPU pipeline-parallel handoff and tensor-parallel
sharding invariants in `hix2` (`abi/common/hix2_pp_abi.h`,
`kernels/hip/common/p2p_pp_handoff.hip`, `src/hal/p2p_pp.zig`, `src/sched/pp_plan.zig`):
1. Monotone 32-bit wraparound sequence ordering `ppSeqBefore` (`BitVec 32`),
   non-zero initial sequence `ppSeqInit = 1`, and double-buffered slot non-aliasing
   (`ppSlot seq = seq % 2`, including across `0xFFFFFFFF -> 0x00000000` wraparound).
2. Stage-DAG deadlock freedom & `S`-step progress across `S ≥ 2` stages where
   stage `s` waits only on `s - 1` and stage `0` starts ready.
3. Contiguous `S`-stage layer partitioning soundness (`0 = b_0 < ... < b_S = L`):
   exact boundary endpoints, strict monotonicity, pairwise disjointness, and
   complete coverage of `[0, L)`.
4. Arbitrary non-power-of-2 `TP=N` (`world ≥ 1`, including `TP=3`) balanced
   remainder sharding (`shardCount`, `shardStart`): exact sum `= total`,
   `±1` balance, pairwise disjointness, and complete coverage of `[0, total)`.
   Scope note: models the unrotated, unit-1 base partition (`unit_align = 1`,
   `rotate_shift = 0`); `src/sched/tp_policy.zig`'s `computeBalancedShard`
   layer-rotated / multi-unit alignment parameters are outside this theorem.
-/

namespace Hix2Formal.PpHandoff

/-! ## 1. Monotone 32-Bit Wraparound Sequence & Double-Buffer Slot Non-Aliasing -/

/-- Signed 32-bit modular ordering: `static_cast<int32_t>(flag - seq) < 0`. -/
def ppSeqBefore (flag seq : BitVec 32) : Bool :=
  (flag - seq).msb

/-- Initial sequence value (strictly non-zero so `0` unambiguously means "unwritten"). -/
def ppSeqInit : BitVec 32 := 1#32

theorem ppSeqInit_nonzero : ppSeqInit ≠ 0#32 := by
  decide

theorem ppSeqBefore_self (seq : BitVec 32) : ppSeqBefore seq seq = false := by
  simp [ppSeqBefore]

theorem ppSeqBefore_init_after_zero : ppSeqBefore 0#32 ppSeqInit = true := by
  decide

/--
For any forward step `0 < d < 2^31`, `seq` precedes `seq + d` in signed 32-bit
wraparound ordering, and `seq + d` does not precede `seq`.
-/
theorem ppSeqBefore_forward_step (seq d : BitVec 32)
    (hPos : 0#32 < d) (hHalf : d < 0x80000000#32) :
    ppSeqBefore seq (seq + d) = true ∧ ppSeqBefore (seq + d) seq = false := by
  have hdPos : 0 < d.toNat := by simpa [BitVec.lt_def] using hPos
  have hdHalf : d.toNat < 2 ^ 31 := by simpa [BitVec.lt_def] using hHalf
  have hsLt : seq.toNat < 2 ^ 32 := seq.isLt
  unfold ppSeqBefore
  rw [BitVec.msb_eq_decide, BitVec.msb_eq_decide,
      BitVec.toNat_sub, BitVec.toNat_sub, BitVec.toNat_add]
  have h1 : 2 ^ (32 - 1) ≤ (2 ^ 32 - (seq.toNat + d.toNat) % 2 ^ 32 + seq.toNat) % 2 ^ 32 := by
    omega
  have h2 : ¬ (2 ^ (32 - 1) ≤ (2 ^ 32 - seq.toNat + (seq.toNat + d.toNat) % 2 ^ 32) % 2 ^ 32) := by
    omega
  simp [h1]
  omega

theorem ppSeqBefore_succ (seq : BitVec 32) : ppSeqBefore seq (seq + 1#32) = true :=
  (ppSeqBefore_forward_step seq 1#32 (by decide) (by decide)).1

theorem ppSeqBefore_wraparound :
    ppSeqBefore 0xFFFFFFFF#32 0x00000000#32 = true ∧
    ppSeqBefore 0x00000000#32 0xFFFFFFFF#32 = false := by
  decide

/-- Double-buffered PP handoff slot index `slot = seq % 2`. -/
def ppSlot (seq : Nat) : Nat := seq % 2

theorem ppSlot_lt_two (seq : Nat) : ppSlot seq < 2 := by
  unfold ppSlot
  omega

theorem ppSlot_succ_ne (seq : Nat) : ppSlot (seq + 1) ≠ ppSlot seq := by
  unfold ppSlot
  omega

theorem ppSlot_add_two (seq : Nat) : ppSlot (seq + 2) = ppSlot seq := by
  unfold ppSlot
  omega

/-- Because `2^32` is even, 32-bit wraparound preserves alternating double-buffer parity. -/
theorem ppSlot_u32_succ_ne (seq : BitVec 32) :
    ppSlot (seq + 1#32).toNat ≠ ppSlot seq.toNat := by
  unfold ppSlot
  have hsLt : seq.toNat < 2 ^ 32 := seq.isLt
  rw [BitVec.toNat_add]
  have hOne : (1#32).toNat = 1 := rfl
  rw [hOne]
  omega

/-- Double-buffered handoff buffer offset `slot * maxBytes + off`. -/
def ppSlotAddr (slot maxBytes off : Nat) : Nat :=
  slot * maxBytes + off

theorem ppSlotAddr_disjoint {slot1 slot2 maxBytes off1 off2 : Nat}
    (ho1 : off1 < maxBytes) (ho2 : off2 < maxBytes)
    (hEq : ppSlotAddr slot1 maxBytes off1 = ppSlotAddr slot2 maxBytes off2) :
    slot1 = slot2 ∧ off1 = off2 := by
  unfold ppSlotAddr at hEq
  have hOff : off1 = off2 := by
    have hm := congrArg (· % maxBytes) hEq
    simpa [Nat.add_mod, Nat.mul_mod_left, Nat.mod_eq_of_lt ho1, Nat.mod_eq_of_lt ho2] using hm
  subst hOff
  have hPos : 0 < maxBytes := Nat.lt_of_le_of_lt (Nat.zero_le _) ho1
  have hSlot : slot1 = slot2 :=
    Nat.eq_of_mul_eq_mul_right hPos (Nat.add_right_cancel hEq)
  exact ⟨hSlot, rfl⟩

theorem ppSlotAddr_consecutive_seq_disjoint {seq : BitVec 32} {maxBytes off1 off2 : Nat}
    (ho1 : off1 < maxBytes) (ho2 : off2 < maxBytes) :
    ppSlotAddr (ppSlot (seq + 1#32).toNat) maxBytes off1 ≠
    ppSlotAddr (ppSlot seq.toNat) maxBytes off2 := by
  intro hEq
  have ⟨hSlot, _⟩ := ppSlotAddr_disjoint ho1 ho2 hEq
  exact ppSlot_u32_succ_ne seq hSlot

/-! ## 2. Stage-DAG Deadlock Freedom & `S`-Step Progress (`S ≥ 2`) -/

/-- Dependency edge of pipeline stage `s`: stage `0` has no predecessor; stage `s+1` waits on `s`. -/
def stagePred (s : Nat) : Option Nat :=
  match s with
  | 0 => none
  | p + 1 => some p

/-- Wait graph is strictly decreasing (`pred < s`), eliminating wait cycles. -/
theorem stagePred_strict_lt {s p : Nat} (h : stagePred s = some p) : p < s := by
  cases s with
  | zero => simp [stagePred] at h
  | succ k =>
    simp [stagePred] at h
    omega

/-- Predicate: stage `s` is ready when `done` stages `[0, done)` have completed. -/
def stageReady (done s : Nat) : Bool :=
  match stagePred s with
  | none => true
  | some p => p < done

theorem stage0_starts_ready : stageReady 0 0 = true := by
  rfl

theorem stage_ready_of_pred_done (done s : Nat) (h : s ≤ done) :
    stageReady done s = true := by
  cases s with
  | zero => rfl
  | succ p =>
    simp only [stageReady, stagePred, decide_eq_true_eq]
    omega

/-- Synchronous advance step: executes the next ready stage if `done < numStages`. -/
def dagStep (numStages done : Nat) : Nat :=
  if done < numStages && stageReady done done then done + 1 else done

/-- Iterating `dagStep` `k` times from initial state `done`. -/
def dagRun (numStages : Nat) : Nat → Nat → Nat
  | 0, done => done
  | k + 1, done => dagRun numStages k (dagStep numStages done)

/-- Deadlock freedom: while `done < numStages` (`numStages ≥ 2`), stage `done` is ready and advances. -/
theorem stage_dag_no_deadlock (numStages done : Nat) (_hS : 2 ≤ numStages)
    (hLt : done < numStages) :
    stageReady done done = true ∧ dagStep numStages done = done + 1 := by
  have hReady : stageReady done done = true := stage_ready_of_pred_done done done (Nat.le_refl _)
  exact ⟨hReady, by simp [dagStep, hLt, hReady]⟩

/-- General progress: starting from `done`, `k` steps advance to `min (done + k) numStages`. -/
theorem stage_dag_run_eq (numStages k done : Nat) (_hLe : done ≤ numStages) :
    dagRun numStages k done = min (done + k) numStages := by
  induction k generalizing done with
  | zero =>
    simp [dagRun]
    omega
  | succ k ih =>
    simp only [dagRun]
    by_cases hLt : done < numStages
    · have hReady : stageReady done done = true := stage_ready_of_pred_done done done (Nat.le_refl _)
      have hStep : dagStep numStages done = done + 1 := by simp [dagStep, hLt, hReady]
      rw [hStep, ih (done + 1) (by omega)]
      omega
    · have hStep : dagStep numStages done = done := by simp [dagStep, hLt]
      rw [hStep, ih done (by omega)]
      omega

/-- Every stage `0..S-1` reaches completion in exactly `S` steps for any `S ≥ 2`. -/
theorem stage_dag_finishes_in_S_steps (numStages : Nat) (_hS : 2 ≤ numStages) :
    dagRun numStages numStages 0 = numStages := by
  rw [stage_dag_run_eq numStages numStages 0 (Nat.zero_le _)]
  omega

/-! ## 3. Contiguous `S`-Stage Layer Partitioning Soundness -/

/-- Valid contiguous boundary partition `0 = b 0 < b 1 < ... < b S = L`. -/
structure LayerPartition (numStages numLayers : Nat) where
  bound : Nat → Nat
  hStart : bound 0 = 0
  hEnd : bound numStages = numLayers
  hStrictMono : ∀ s, s < numStages → bound s < bound (s + 1)

theorem LayerPartition.mono_le {S L : Nat} (p : LayerPartition S L)
    {a b : Nat} (hab : a ≤ b) (hb : b ≤ S) :
    p.bound a ≤ p.bound b := by
  induction b with
  | zero =>
    have : a = 0 := by omega
    subst this
    exact Nat.le_refl _
  | succ k ih =>
    by_cases hEq : a = k + 1
    · subst hEq; exact Nat.le_refl _
    · have h1 := ih (by omega) (by omega)
      have h2 := p.hStrictMono k (by omega)
      omega

theorem LayerPartition.strict_lt {S L : Nat} (p : LayerPartition S L)
    {a b : Nat} (hab : a < b) (hb : b ≤ S) :
    p.bound a < p.bound b := by
  have h1 := p.hStrictMono a (by omega)
  have h2 := p.mono_le (by omega : a + 1 ≤ b) hb
  omega

/-- Pairwise disjointness: no layer `l` belongs to two distinct pipeline stages. -/
theorem layer_partition_disjoint {S L : Nat} (p : LayerPartition S L)
    {s1 s2 l : Nat} (hs1 : s1 < S) (hs2 : s2 < S)
    (h1 : p.bound s1 ≤ l ∧ l < p.bound (s1 + 1))
    (h2 : p.bound s2 ≤ l ∧ l < p.bound (s2 + 1)) :
    s1 = s2 := by
  rcases Nat.lt_trichotomy s1 s2 with hLt | hEq | hGt
  · have hM := p.mono_le (by omega : s1 + 1 ≤ s2) (by omega)
    omega
  · exact hEq
  · have hM := p.mono_le (by omega : s2 + 1 ≤ s1) (by omega)
    omega

/-- Complete coverage: every layer `l < L` is owned by some stage `s < S`. -/
theorem layer_partition_covers {S L : Nat} (p : LayerPartition S L)
    {l : Nat} (hl : l < L) :
    ∃ s, s < S ∧ p.bound s ≤ l ∧ l < p.bound (s + 1) := by
  have aux : ∀ k, k ≤ S → l < p.bound k → ∃ s, s < k ∧ p.bound s ≤ l ∧ l < p.bound (s + 1) := by
    intro k
    induction k with
    | zero =>
      intro _ h
      rw [p.hStart] at h
      omega
    | succ k ih =>
      intro hk hLt
      by_cases hPrev : l < p.bound k
      · obtain ⟨s, hs, hsLo, hsHi⟩ := ih (by omega) hPrev
        exact ⟨s, by omega, hsLo, hsHi⟩
      · exact ⟨k, by omega, by omega, hLt⟩
  exact aux S (Nat.le_refl _) (by rw [p.hEnd]; exact hl)

/-- Sum of stage layer counts equals `L` via telescoping over `bound`. -/
def sumRange (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => sumRange f n + f n

theorem layer_partition_count_sum {S L : Nat} (p : LayerPartition S L) :
    sumRange (fun s => p.bound (s + 1) - p.bound s) S = L := by
  have aux : ∀ k, k ≤ S → sumRange (fun s => p.bound (s + 1) - p.bound s) k = p.bound k := by
    intro k
    induction k with
    | zero =>
      intro _
      simp [sumRange, p.hStart]
    | succ k ih =>
      intro hk
      simp only [sumRange]
      rw [ih (by omega)]
      have hStep := p.hStrictMono k (by omega)
      omega
  rw [aux S (Nat.le_refl _), p.hEnd]

/-- Balanced floor-based stage boundary `(s * L) / S`. -/
def balancedBound (s L S : Nat) : Nat := (s * L) / S

theorem balancedBound_zero (L S : Nat) : balancedBound 0 L S = 0 := by
  simp [balancedBound]

theorem balancedBound_end (L S : Nat) (hS : 0 < S) : balancedBound S L S = L := by
  unfold balancedBound
  exact Nat.mul_div_right L hS

theorem balancedBound_strict_mono (s L S : Nat) (hS : 0 < S) (hSL : S ≤ L) :
    balancedBound s L S < balancedBound (s + 1) L S := by
  unfold balancedBound
  have hEq : (s + 1) * L = s * L + L := by rw [Nat.add_mul, Nat.one_mul]
  rw [hEq]
  have hGe : s * L + S ≤ s * L + L := by omega
  have h1 : (s * L + S) / S ≤ (s * L + L) / S := Nat.div_le_div_right hGe
  have h2 : (s * L + S) / S = s * L / S + 1 := Nat.add_div_right (s * L) hS
  omega

/-- Canonical balanced `S`-stage partition of `L` layers when `0 < S ≤ L`. -/
def balancedPartition (S L : Nat) (hS : 0 < S) (hSL : S ≤ L) : LayerPartition S L where
  bound := fun s => balancedBound s L S
  hStart := balancedBound_zero L S
  hEnd := balancedBound_end L S hS
  hStrictMono := fun s _ => balancedBound_strict_mono s L S hS hSL

/-! ## 4. Arbitrary `TP=N` (`world ≥ 1`, incl. `TP=3`) Balanced Remainder Sharding -/

/-- Element count owned by rank `r` when sharding `total` items across `world` ranks. -/
def shardCount (r total world : Nat) : Nat :=
  total / world + if r < total % world then 1 else 0

/-- Starting offset owned by rank `r` under balanced remainder sharding. -/
def shardStart (r total world : Nat) : Nat :=
  r * (total / world) + min r (total % world)

theorem shardStart_zero (total world : Nat) : shardStart 0 total world = 0 := by
  simp [shardStart]

theorem shardStart_succ (r total world : Nat) :
    shardStart (r + 1) total world = shardStart r total world + shardCount r total world := by
  unfold shardStart shardCount
  rw [Nat.add_mul, Nat.one_mul]
  by_cases h : r < total % world
  · simp [h]
    omega
  · simp [h]
    omega

theorem shardStart_end (total world : Nat) (hW : 0 < world) :
    shardStart world total world = total := by
  unfold shardStart
  have hRem : total % world < world := Nat.mod_lt total hW
  have hMin : min world (total % world) = total % world := by omega
  rw [hMin]
  have hDM := Nat.div_add_mod total world
  omega

/-- Exact sum of shard counts across all `world` ranks equals `total`. -/
theorem shardCount_sum_eq_total (total world : Nat) (hW : 0 < world) :
    sumRange (fun r => shardCount r total world) world = total := by
  have aux : ∀ k, sumRange (fun r => shardCount r total world) k = shardStart k total world := by
    intro k
    induction k with
    | zero => simp [sumRange, shardStart]
    | succ k ih =>
      simp only [sumRange]
      rw [ih, ← shardStart_succ]
  rw [aux world, shardStart_end total world hW]

/-- Every pair of ranks differs by at most 1 element. -/
theorem shard_balanced (r1 r2 total world : Nat) :
    shardCount r1 total world ≤ shardCount r2 total world + 1 := by
  unfold shardCount
  split <;> split <;> omega

theorem shardStart_mono (total world : Nat) {a b : Nat} (hab : a ≤ b) :
    shardStart a total world ≤ shardStart b total world := by
  unfold shardStart
  have hMul : a * (total / world) ≤ b * (total / world) := Nat.mul_le_mul_right _ hab
  omega

/-- Pairwise disjointness across all ranks `r1, r2 < world`. -/
theorem shard_disjoint {r1 r2 total world i : Nat}
    (h1 : shardStart r1 total world ≤ i ∧ i < shardStart r1 total world + shardCount r1 total world)
    (h2 : shardStart r2 total world ≤ i ∧ i < shardStart r2 total world + shardCount r2 total world) :
    r1 = r2 := by
  rw [← shardStart_succ] at h1 h2
  rcases Nat.lt_trichotomy r1 r2 with hLt | hEq | hGt
  · have hM := shardStart_mono total world (by omega : r1 + 1 ≤ r2)
    omega
  · exact hEq
  · have hM := shardStart_mono total world (by omega : r2 + 1 ≤ r1)
    omega

/-- Complete coverage: every index `i < total` belongs to some rank `r < world`. -/
theorem shard_covers {total world i : Nat} (hW : 0 < world) (hi : i < total) :
    ∃ r, r < world ∧
      shardStart r total world ≤ i ∧
      i < shardStart r total world + shardCount r total world := by
  have aux : ∀ k, i < shardStart k total world →
      ∃ r, r < k ∧ shardStart r total world ≤ i ∧ i < shardStart (r + 1) total world := by
    intro k
    induction k with
    | zero =>
      intro h
      rw [shardStart_zero] at h
      omega
    | succ k ih =>
      intro hLt
      by_cases hPrev : i < shardStart k total world
      · obtain ⟨r, hr, hLo, hHi⟩ := ih hPrev
        exact ⟨r, by omega, hLo, hHi⟩
      · exact ⟨k, by omega, by omega, hLt⟩
  obtain ⟨r, hr, hLo, hHi⟩ := aux world (by rw [shardStart_end total world hW]; exact hi)
  exact ⟨r, hr, hLo, by rw [← shardStart_succ]; exact hHi⟩

/-- Concrete check for non-power-of-2 `TP=3` sharding `total = 10 -> [4, 3, 3]`. -/
theorem shard_tp3_example :
    shardCount 0 10 3 = 4 ∧ shardCount 1 10 3 = 3 ∧ shardCount 2 10 3 = 3 ∧
    shardStart 0 10 3 = 0 ∧ shardStart 1 10 3 = 4 ∧ shardStart 2 10 3 = 7 ∧
    sumRange (fun r => shardCount r 10 3) 3 = 10 := by
  decide

end Hix2Formal.PpHandoff
