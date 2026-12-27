/-!
# Speculative Rejection Sampling & Prefix Verification Proofs

Formalizes and proves the exact discrete mass-conservation and rollback-safety
invariants used across `hix2` speculative decoding (MTP / DFlash2 / eagle-style
prefix verification):
1. Exact integer/scaled-mass discrete rejection sampling:
   - `accept(x) = min(p(x), q(x))`, `residual(x) = p(x) - min(p(x), q(x))`
   - Pointwise and finite-support conservation (`accept + residual = p`)
   - Zero-rejection identity when `q = p`
   - Residual vs rejected draft mass balance when total masses match
   - Exact rescaled marginal recovery
2. Speculative prefix verification & rollback invariants:
   - `accepted ≤ nDraft ≤ maxDraft`
   - Speculative prefix verification bounds & rollback safety (linear mode:
     `lastTargetRow = accepted`; tree mode: separate `lastNodeIdx` cursor bounds
     matching `src/spec/verify_core.zig:648-663` where `n_accepted = 2`, `last_node_idx = 4`)
   - Monotonic bounded `kvLen' = kvLen + accepted + 1`
   - Equivalence of speculative write + rollback + bonus commit
   - Confidence-gating shortening (`n' ≤ nDraft`) preserves all invariants
   - Multi-step `kvLen` upper bound
-/

namespace Hix2Formal.SpecVerify

/-! ## 1. Discrete Scaled-Mass Rejection Sampling Conservation -/

/-- Accepted mass at token `x` under target mass `px` and draft mass `qx`. -/
def acceptMass (px qx : Nat) : Nat :=
  min px qx

/-- Unnormalized residual mass at token `x`: `p(x) - min(p(x), q(x))`. -/
def residualMass (px qx : Nat) : Nat :=
  px - min px qx

theorem accept_le_target (px qx : Nat) : acceptMass px qx ≤ px := by
  unfold acceptMass
  omega

theorem accept_le_draft (px qx : Nat) : acceptMass px qx ≤ qx := by
  unfold acceptMass
  omega

theorem accept_add_residual_eq (px qx : Nat) :
    acceptMass px qx + residualMass px qx = px := by
  unfold acceptMass residualMass
  omega

theorem residual_pos_iff (px qx : Nat) :
    0 < residualMass px qx ↔ qx < px := by
  unfold residualMass
  omega

theorem residual_eq_zero_of_le (px qx : Nat) (h : px ≤ qx) :
    residualMass px qx = 0 := by
  unfold residualMass
  omega

/-- When draft equals target (`q = p`), rejection probability is identically zero. -/
theorem zero_rejection_when_eq (px : Nat) :
    acceptMass px px = px ∧ residualMass px px = 0 := by
  unfold acceptMass residualMass
  omega

/-- Sum of target/draft masses over a finite support list. -/
def sumMass {α : Type} (f : α → Nat) : List α → Nat
  | [] => 0
  | x :: xs => f x + sumMass f xs

/-- Sum of accepted masses over a finite support list. -/
def sumAccept {α : Type} (p q : α → Nat) : List α → Nat
  | [] => 0
  | x :: xs => acceptMass (p x) (q x) + sumAccept p q xs

/-- Sum of residual masses over a finite support list. -/
def sumResidual {α : Type} (p q : α → Nat) : List α → Nat
  | [] => 0
  | x :: xs => residualMass (p x) (q x) + sumResidual p q xs

theorem sumAccept_le_sumTarget {α : Type} (p q : α → Nat) (xs : List α) :
    sumAccept p q xs ≤ sumMass p xs := by
  induction xs with
  | nil => simp [sumAccept, sumMass]
  | cons x xs ih =>
    simp only [sumAccept, sumMass]
    have hx := accept_le_target (p x) (q x)
    omega

theorem sumAccept_le_sumDraft {α : Type} (p q : α → Nat) (xs : List α) :
    sumAccept p q xs ≤ sumMass q xs := by
  induction xs with
  | nil => simp [sumAccept, sumMass]
  | cons x xs ih =>
    simp only [sumAccept, sumMass]
    have hx := accept_le_draft (p x) (q x)
    omega

/-- Finite-support pointwise conservation: `sumAccept + sumResidual = sumMass p`. -/
theorem sumAccept_add_sumResidual_eq {α : Type} (p q : α → Nat) (xs : List α) :
    sumAccept p q xs + sumResidual p q xs = sumMass p xs := by
  induction xs with
  | nil => simp [sumAccept, sumResidual, sumMass]
  | cons x xs ih =>
    simp only [sumAccept, sumResidual, sumMass]
    have hx := accept_add_residual_eq (p x) (q x)
    omega

/-- Total residual mass over any finite support equals `total_p - sum accept`. -/
theorem sumResidual_eq_sub {α : Type} (p q : α → Nat) (xs : List α) :
    sumResidual p q xs = sumMass p xs - sumAccept p q xs := by
  have h := sumAccept_add_sumResidual_eq p q xs
  omega

/-- Zero-rejection identity over any finite support when `q = p`. -/
theorem zero_rejection_support {α : Type} (p : α → Nat) (xs : List α) :
    sumAccept p p xs = sumMass p xs ∧ sumResidual p p xs = 0 := by
  induction xs with
  | nil => simp [sumAccept, sumResidual, sumMass]
  | cons x xs ih =>
    simp only [sumAccept, sumResidual, sumMass]
    have hx := zero_rejection_when_eq (p x)
    omega

/-- When target and draft share total mass, total residual mass equals total rejected draft mass. -/
theorem residual_eq_rejected_draft_mass {α : Type} (p q : α → Nat) (xs : List α)
    (hTot : sumMass p xs = sumMass q xs) :
    sumResidual p q xs = sumMass q xs - sumAccept p q xs := by
  have h := sumResidual_eq_sub p q xs
  omega

/--
Exact normalized rejection-sampling marginal identity matching `src/spec/verify_core.zig:527-558`.

Explicit normalization and support premises:
- `hZ : 0 < Z` (positive total mass / normalization constant)
- `hSumP : sumMass p xs = Z` (`p / Z` is a normalized distribution over `xs`)
- `hSumQ : sumMass q xs = Z` (`q / Z` is a normalized distribution over `xs`)
- `hSupp : ∀ y, y ∉ xs → residualMass (p y) (q y) = 0` (`xs` covers all nonzero residual mass)
- `hR : 0 < sumResidual p q xs` (nonzero rejection event mass `R / Z`)

Proves simultaneously:
1. Acceptance probability + rejection probability sum to `1`: `sumAccept/Z + R/Z = 1`
2. Normalized conditional resampling mass over `xs` equals `1`: `R/R = 1`
3. Marginal recovery: `min(p x, q x)/Z + (R/Z) * (residual x / R) = p x / Z`
   (the accepted branch is NOT multiplied by `R`)
4. Zero residual mass outside `xs`.
-/
theorem normalized_marginal_eq_target {α : Type} (p q : α → Nat) (xs : List α) (x : α)
    (Z : Nat)
    (hZ : 0 < Z)
    (hSumP : sumMass p xs = Z)
    (hSumQ : sumMass q xs = Z)
    (hSupp : ∀ y, y ∉ xs → residualMass (p y) (q y) = 0)
    (hR : 0 < sumResidual p q xs) :
    let R := sumResidual p q xs
    let pAcc : Rat := (acceptMass (p x) (q x) : Rat) / (Z : Rat)
    let pRej : Rat := (R : Rat) / (Z : Rat)
    let pCond : Rat := (residualMass (p x) (q x) : Rat) / (R : Rat)
    (sumAccept p q xs : Rat) / (Z : Rat) + pRej = 1 ∧
    (R : Rat) / (R : Rat) = 1 ∧
    pAcc + pRej * pCond = (p x : Rat) / (Z : Rat) ∧
    (∀ y, y ∉ xs → (residualMass (p y) (q y) : Rat) / (R : Rat) = 0) := by
  dsimp only
  have hZne : (Z : Rat) ≠ 0 := by
    exact_mod_cast Nat.ne_of_gt hZ
  have hRne : (sumResidual p q xs : Rat) ≠ 0 := by
    exact_mod_cast Nat.ne_of_gt hR
  have hProbSum : (sumAccept p q xs : Rat) / (Z : Rat) +
      (sumResidual p q xs : Rat) / (Z : Rat) = 1 := by
    rw [Rat.div_def, Rat.div_def, ← Rat.add_mul, ← Rat.natCast_add,
        sumAccept_add_sumResidual_eq, hSumP, Rat.mul_inv_cancel _ hZne]
  have hCondSum : (sumResidual p q xs : Rat) / (sumResidual p q xs : Rat) = 1 := by
    rw [Rat.div_def]
    exact Rat.mul_inv_cancel _ hRne
  have hCancel :
      ((sumResidual p q xs : Rat) / (Z : Rat)) *
        ((residualMass (p x) (q x) : Rat) / (sumResidual p q xs : Rat)) =
      (residualMass (p x) (q x) : Rat) / (Z : Rat) := by
    rw [Rat.div_def, Rat.div_def, Rat.div_def]
    calc
      ((sumResidual p q xs : Rat) * (Z : Rat)⁻¹) *
          ((residualMass (p x) (q x) : Rat) * (sumResidual p q xs : Rat)⁻¹)
        = (Z : Rat)⁻¹ * ((sumResidual p q xs : Rat) *
            ((residualMass (p x) (q x) : Rat) * (sumResidual p q xs : Rat)⁻¹)) := by
            rw [Rat.mul_comm (sumResidual p q xs : Rat) (Z : Rat)⁻¹, Rat.mul_assoc]
      _ = (Z : Rat)⁻¹ * (((sumResidual p q xs : Rat) * (sumResidual p q xs : Rat)⁻¹) *
            (residualMass (p x) (q x) : Rat)) := by
            rw [Rat.mul_comm (residualMass (p x) (q x) : Rat), Rat.mul_assoc]
      _ = (Z : Rat)⁻¹ * (1 * (residualMass (p x) (q x) : Rat)) := by
            rw [Rat.mul_inv_cancel _ hRne]
      _ = (residualMass (p x) (q x) : Rat) * (Z : Rat)⁻¹ := by
            rw [Rat.one_mul, Rat.mul_comm]
  have hMarg : (acceptMass (p x) (q x) : Rat) / (Z : Rat) +
      ((sumResidual p q xs : Rat) / (Z : Rat)) *
        ((residualMass (p x) (q x) : Rat) / (sumResidual p q xs : Rat)) =
      (p x : Rat) / (Z : Rat) := by
    rw [hCancel, Rat.div_def, Rat.div_def, Rat.div_def, ← Rat.add_mul]
    have hNat : acceptMass (p x) (q x) + residualMass (p x) (q x) = p x :=
      accept_add_residual_eq (p x) (q x)
    rw [← Rat.natCast_add, hNat]
  have hOut : ∀ y, y ∉ xs → (residualMass (p y) (q y) : Rat) / (sumResidual p q xs : Rat) = 0 := by
    intro y hy
    rw [hSupp y hy]
    simp [Rat.div_def]
  have _ : sumMass q xs = Z := hSumQ
  exact ⟨hProbSum, hCondSum, hMarg, hOut⟩

/--
Same normalized marginal identity written directly in terms of integer-scaled `accept` and
conditional rejection `R * residual`: when `R = sumResidual p q xs > 0`, dividing out `R`
gives `min(p(x), q(x)) + (R * residual(x)) / R = p(x)`.
-/
theorem scaled_conditional_marginal_eq_target {α : Type} (p q : α → Nat) (xs : List α) (x : α)
    (hR : 0 < sumResidual p q xs) :
    acceptMass (p x) (q x) + (sumResidual p q xs * residualMass (p x) (q x)) / sumResidual p q xs = p x := by
  rw [Nat.mul_div_cancel_left _ hR, accept_add_residual_eq]

/--
When `sumMass p xs = sumMass q xs = Z > 0` and total rejection mass is zero
(`sumResidual p q xs = 0`), every token in the support has `acceptMass (p x) (q x) = p x`,
the acceptance probability over `xs` is `1`, and the accept-only normalized marginal
equals `p(x) / Z`.
-/
theorem normalized_marginal_zero_reject {α : Type} (p q : α → Nat) (xs : List α) (x : α)
    (Z : Nat) (hZ : 0 < Z) (hSumP : sumMass p xs = Z) (hSumQ : sumMass q xs = Z)
    (hx : x ∈ xs) (hR0 : sumResidual p q xs = 0) :
    (sumAccept p q xs : Rat) / (Z : Rat) = 1 ∧
    (acceptMass (p x) (q x) : Rat) / (Z : Rat) = (p x : Rat) / (Z : Rat) := by
  have hZne : (Z : Rat) ≠ 0 := by
    exact_mod_cast Nat.ne_of_gt hZ
  have hAccTot : sumAccept p q xs = Z := by
    have h := sumAccept_add_sumResidual_eq p q xs
    omega
  have _ : sumMass q xs = Z := hSumQ
  have hAccOne : (sumAccept p q xs : Rat) / (Z : Rat) = 1 := by
    rw [hAccTot, Rat.div_def]
    exact Rat.mul_inv_cancel _ hZne
  have hResZero : ∀ ys : List α, x ∈ ys → sumResidual p q ys = 0 → residualMass (p x) (q x) = 0 := by
    intro ys
    induction ys with
    | nil => intro h; simp at h
    | cons y rest ih =>
      intro hMem hSum
      simp only [sumResidual] at hSum
      have hY : residualMass (p y) (q y) = 0 := by omega
      have hRest : sumResidual p q rest = 0 := by omega
      cases hMem with
      | head => exact hY
      | tail _ hIn => exact ih hIn hRest
  have hRx : residualMass (p x) (q x) = 0 := hResZero xs hx hR0
  have hAccEq : acceptMass (p x) (q x) = p x := by
    have h := accept_add_residual_eq (p x) (q x)
    omega
  exact ⟨hAccOne, by rw [hAccEq]⟩

/-! ## 2. Linear Speculative Prefix Verification & Rollback Invariants -/

/-- State of one **linear-mode** speculative prefix verification step (root `0`, chain `0→1→…→nDraft`). -/
structure VerifyStep where
  kvLen : Nat
  maxDraft : Nat
  nDraft : Nat
  accepted : Nat
  hDraftLe : nDraft ≤ maxDraft
  hAccLe : accepted ≤ nDraft
  deriving DecidableEq, Repr

/--
In **linear mode** only, the verifier's target row cursor (`last_node_idx`) equals `accepted`.
For tree-mode verification (where skipped sibling nodes cause `lastNodeIdx > accepted`),
see `TreeVerifyStep` in §3 below.
-/
def lastTargetRow (accepted : Nat) : Nat :=
  accepted

/-- Updated KV-cache length after committing `accepted` draft tokens plus 1 target token. -/
def nextKvLen (kvLen accepted : Nat) : Nat :=
  kvLen + accepted + 1

/-- Core acceptance bounds: `accepted ≤ nDraft ≤ maxDraft`. -/
theorem verify_accepted_bounds (s : VerifyStep) :
    s.accepted ≤ s.nDraft ∧ s.nDraft ≤ s.maxDraft ∧ s.accepted ≤ s.maxDraft := by
  have := s.hDraftLe
  have := s.hAccLe
  omega

/-- `lastTargetRow` equals `accepted`, is within draft bounds, and never exceeds `accepted`. -/
theorem last_target_row_safe (s : VerifyStep) :
    lastTargetRow s.accepted = s.accepted ∧
    lastTargetRow s.accepted ≤ s.nDraft ∧
    lastTargetRow s.accepted ≤ s.maxDraft ∧
    ¬ (lastTargetRow s.accepted > s.accepted) := by
  unfold lastTargetRow
  have := s.hDraftLe
  have := s.hAccLe
  omega

/-- Any rejected draft slot `slot > accepted` is never selected as `lastTargetRow`. -/
theorem no_rejected_draft_slot_selected (s : VerifyStep) (slot : Nat)
    (hRej : s.accepted < slot) :
    lastTargetRow s.accepted ≠ slot := by
  unfold lastTargetRow
  omega

/-- `kv_len' = kv_len + accepted + 1` strictly increases and is bounded by `nDraft` and `maxDraft`. -/
theorem kv_len_monotone_and_bounded (s : VerifyStep) :
    s.kvLen < nextKvLen s.kvLen s.accepted ∧
    nextKvLen s.kvLen s.accepted ≤ s.kvLen + s.nDraft + 1 ∧
    nextKvLen s.kvLen s.accepted ≤ s.kvLen + s.maxDraft + 1 := by
  unfold nextKvLen
  have := s.hDraftLe
  have := s.hAccLe
  omega

/-- Writing `nDraft` speculative KV slots, rolling back `nDraft - accepted`, and appending 1 yields `nextKvLen`. -/
theorem rollback_kv_len_exact (s : VerifyStep) :
    (s.kvLen + s.nDraft) - (s.nDraft - s.accepted) + 1 = nextKvLen s.kvLen s.accepted := by
  unfold nextKvLen
  have := s.hAccLe
  omega

/--
Confidence-gating shortening: reducing `nDraft` to `n' ≤ nDraft` and clamping `accepted`
to `min accepted n'` preserves all verification, row-index, and KV-length bounds.
-/
def confidenceGate (s : VerifyStep) (n' : Nat) (hShort : n' ≤ s.nDraft) : VerifyStep where
  kvLen := s.kvLen
  maxDraft := s.maxDraft
  nDraft := n'
  accepted := min s.accepted n'
  hDraftLe := Nat.le_trans hShort s.hDraftLe
  hAccLe := Nat.min_le_right s.accepted n'

theorem confidence_gate_preserves_invariants (s : VerifyStep) (n' : Nat)
    (hShort : n' ≤ s.nDraft) :
    let s' := confidenceGate s n' hShort
    s'.accepted ≤ s'.nDraft ∧
    s'.nDraft ≤ s.nDraft ∧
    s'.nDraft ≤ s.maxDraft ∧
    lastTargetRow s'.accepted = s'.accepted ∧
    nextKvLen s'.kvLen s'.accepted ≤ nextKvLen s.kvLen s.accepted := by
  simp only [confidenceGate, lastTargetRow, nextKvLen]
  have := s.hDraftLe
  have := s.hAccLe
  refine ⟨by omega, hShort, Nat.le_trans hShort s.hDraftLe, ?_, by omega⟩
  trivial

/-- Multi-step KV length upper bound after `k` verify steps capped by `maxDraft`. -/
def advanceKvLenList (kvLen : Nat) : List Nat → Nat
  | [] => kvLen
  | acc :: rest => advanceKvLenList (nextKvLen kvLen acc) rest

theorem multi_step_kv_len_bound (kvLen maxDraft : Nat) (accs : List Nat)
    (hAll : ∀ a ∈ accs, a ≤ maxDraft) :
    kvLen ≤ advanceKvLenList kvLen accs ∧
    advanceKvLenList kvLen accs ≤ kvLen + accs.length * (maxDraft + 1) := by
  induction accs generalizing kvLen with
  | nil =>
    simp [advanceKvLenList]
  | cons a rest ih =>
    have ha : a ≤ maxDraft := hAll a (by simp)
    have hRest : ∀ x ∈ rest, x ≤ maxDraft := fun x hx => hAll x (by simp [hx])
    have ⟨hLo, hHi⟩ := ih (nextKvLen kvLen a) hRest
    simp only [advanceKvLenList, List.length_cons, nextKvLen] at *
    have hMul : (rest.length + 1) * (maxDraft + 1) = rest.length * (maxDraft + 1) + (maxDraft + 1) := by
      rw [Nat.add_mul, Nat.one_mul]
    omega

/-! ## 3. Tree-Mode Verification Node Cursor & Rollback Bounds (`src/spec/verify_core.zig:648-663`) -/

/--
A valid topologically ordered tree path starting at root `0` and ending at `lastNodeIdx`:
each edge `u → v` satisfies `parent v = u` and `u < v < numNodes` (matching
`buildTreeBlockMask`'s `InvalidTreeParentOrder` check in `src/spec/verify_core.zig`).
-/
inductive ValidTreePath (parent : Nat → Nat) (numNodes : Nat) : Nat → Nat → Prop where
  | root (hPos : 0 < numNodes) : ValidTreePath parent numNodes 0 0
  | step {len u v : Nat}
      (prev : ValidTreePath parent numNodes len u)
      (hParent : parent v = u)
      (hLt : u < v)
      (hBound : v < numNodes) :
      ValidTreePath parent numNodes (len + 1) v

/-- Every valid tree path of `accepted` edges satisfies `accepted ≤ lastNodeIdx < numNodes`. -/
theorem tree_path_bounds {parent : Nat → Nat} {numNodes accepted lastNodeIdx : Nat}
    (hp : ValidTreePath parent numNodes accepted lastNodeIdx) :
    accepted ≤ lastNodeIdx ∧ lastNodeIdx < numNodes := by
  induction hp with
  | root hPos => exact ⟨Nat.le_refl 0, hPos⟩
  | step _ _ hLt hBound ih => exact ⟨by omega, hBound⟩

/--
State of one **tree-mode** speculative verification step, tracking `accepted` (matched edges)
separately from `lastNodeIdx` (the verifier's actual row cursor / tree node ID).
-/
structure TreeVerifyStep where
  kvLen : Nat
  maxDraft : Nat
  nDraft : Nat
  numNodes : Nat
  accepted : Nat
  lastNodeIdx : Nat
  parent : Nat → Nat
  hDraftLe : nDraft ≤ maxDraft
  hAccLe : accepted ≤ nDraft
  hPath : ValidTreePath parent numNodes accepted lastNodeIdx

/-- Tree-mode safety: `accepted ≤ lastNodeIdx < numNodes` and monotonic bounded KV advance. -/
theorem tree_verify_step_safe (s : TreeVerifyStep) :
    s.accepted ≤ s.lastNodeIdx ∧
    s.lastNodeIdx < s.numNodes ∧
    s.kvLen < nextKvLen s.kvLen s.accepted ∧
    nextKvLen s.kvLen s.accepted ≤ s.kvLen + s.nDraft + 1 ∧
    nextKvLen s.kvLen s.accepted ≤ s.kvLen + s.maxDraft + 1 := by
  have ⟨hAccNode, hNodeLt⟩ := tree_path_bounds s.hPath
  have := s.hDraftLe
  have := s.hAccLe
  unfold nextKvLen
  exact ⟨hAccNode, hNodeLt, by omega, by omega, by omega⟩

/-- Rollback commit bank index for `bank_by_node` mode (`(baseBank + nodeIdx) % numBanks`). -/
def commitBank (baseBank numBanks nodeIdx : Nat) : Nat :=
  (baseBank + nodeIdx) % numBanks

theorem tree_commit_bank_in_bounds (baseBank numBanks nodeIdx : Nat) (hBanks : 0 < numBanks) :
    commitBank baseBank numBanks nodeIdx < numBanks :=
  Nat.mod_lt _ hBanks

theorem tree_commit_bank_injective {baseBank numBanks n1 n2 : Nat}
    (hn1 : n1 < numBanks) (hn2 : n2 < numBanks)
    (hEq : commitBank baseBank numBanks n1 = commitBank baseBank numBanks n2) :
    n1 = n2 := by
  unfold commitBank at hEq
  rcases Nat.lt_trichotomy n1 n2 with hLt | hSame | hGt
  · have hDiv1 := Nat.div_add_mod (baseBank + n1) numBanks
    have hDiv2 := Nat.div_add_mod (baseBank + n2) numBanks
    have hQle : (baseBank + n1) / numBanks ≤ (baseBank + n2) / numBanks :=
      Nat.div_le_div_right (by omega)
    rcases Nat.lt_or_eq_of_le hQle with hQlt | hQeq
    · have hStep : numBanks * ((baseBank + n1) / numBanks + 1) ≤
          numBanks * ((baseBank + n2) / numBanks) := Nat.mul_le_mul_left numBanks hQlt
      rw [Nat.mul_add, Nat.mul_one] at hStep
      omega
    · rw [hQeq] at hDiv1
      omega
  · exact hSame
  · have hDiv1 := Nat.div_add_mod (baseBank + n1) numBanks
    have hDiv2 := Nat.div_add_mod (baseBank + n2) numBanks
    have hQle : (baseBank + n2) / numBanks ≤ (baseBank + n1) / numBanks :=
      Nat.div_le_div_right (by omega)
    rcases Nat.lt_or_eq_of_le hQle with hQlt | hQeq
    · have hStep : numBanks * ((baseBank + n2) / numBanks + 1) ≤
          numBanks * ((baseBank + n1) / numBanks) := Nat.mul_le_mul_left numBanks hQlt
      rw [Nat.mul_add, Nat.mul_one] at hStep
      omega
    · rw [hQeq] at hDiv2
      omega

/--
Concrete witness matching the checked-in tree test at `src/spec/verify_core.zig:648-663`:
`parents = [0, 0, 0, 1, 2]`, `accepted = 2` (path `0 → 2 → 4`), `lastNodeIdx = 4`,
`baseBank = 1`, `numBanks = 8`, `commitBank = (1 + 4) % 8 = 5`.
-/
def checkedInTreeParent : Nat → Nat
  | 3 => 1
  | 4 => 2
  | _ => 0

theorem checked_in_tree_example :
    ∃ s : TreeVerifyStep,
      s.numNodes = 5 ∧
      s.accepted = 2 ∧
      s.lastNodeIdx = 4 ∧
      s.accepted ≠ s.lastNodeIdx ∧
      s.accepted ≤ s.lastNodeIdx ∧
      s.lastNodeIdx < s.numNodes ∧
      commitBank 1 8 s.lastNodeIdx = 5 := by
  have hPath : ValidTreePath checkedInTreeParent 5 2 4 :=
    .step (.step (.root (by decide)) rfl (by decide) (by decide)) rfl (by decide) (by decide)
  exact ⟨{
    kvLen := 0
    maxDraft := 4
    nDraft := 4
    numNodes := 5
    accepted := 2
    lastNodeIdx := 4
    parent := checkedInTreeParent
    hDraftLe := by decide
    hAccLe := by decide
    hPath := hPath
  }, rfl, rfl, rfl, by show 2 ≠ 4; decide, by show 2 ≤ 4; decide,
     by show 4 < 5; decide, by show commitBank 1 8 4 = 5; decide⟩

/-- Linear mode is the exact special case `parent v = v - 1`, where `lastNodeIdx = accepted`. -/
theorem linear_is_tree_special_case (s : VerifyStep) :
    ValidTreePath (fun v => v - 1) (s.nDraft + 1) s.accepted s.accepted ∧
    lastTargetRow s.accepted = s.accepted := by
  have aux : ∀ k, k ≤ s.nDraft → ValidTreePath (fun v => v - 1) (s.nDraft + 1) k k := by
    intro k
    induction k with
    | zero => intro _; exact .root (by omega)
    | succ k ih =>
      intro hk
      exact .step (ih (by omega)) (by omega) (by omega) (by omega)
  exact ⟨aux s.accepted s.hAccLe, rfl⟩

end Hix2Formal.SpecVerify
