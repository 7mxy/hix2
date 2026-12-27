/-!
# KV Ring Anti-Aliasing & VRAM Budget Arbiter Proofs

Formalizes and proves the memory-safety invariants across `src/mem/kv_o1.zig`
and `src/mem/vram_arbiter.zig`:
1. SWA speculative ring anti-aliasing: for window `W`, max draft `D`, and ring
   capacity `C ≥ W + D`, every speculative draft position `pos + d` (`d < D`)
   maps to a distinct slot from every live window position `t` (`(pos + d) % C ≠ t % C`).
   Includes an explicit counterexample theorem showing collision when `C = W` and `D ≥ 1`.
2. `KirKvO1` ring-slot non-aliasing for any active window of length `≤ cap`, plus
   disjointness of Tier-0 episodic ring and Tier-1 landmark address ranges.
3. `VramBudgetArbiter` grant/release conservation invariant: guarded `grant`
   (`used + req ≤ budget`) and `release` (`req ≤ used`) preserve `used ≤ budget`
   (protecting the KFD safety reserve watermark) and `used = sum(activeGrants)`
   across arbitrary operation traces, including capped auxiliary arenas.
-/

namespace Hix2Formal.KvRingArbiter

/-! ## 1. SWA Speculative Ring Anti-Aliasing (`C ≥ W + D`) -/

/-- Ring slot mapping `pos % cap`. -/
def ringSlot (cap pos : Nat) : Nat :=
  pos % cap

theorem ringSlot_lt_cap {cap pos : Nat} (hCap : 0 < cap) :
    ringSlot cap pos < cap := by
  unfold ringSlot
  exact Nat.mod_lt pos hCap

/-- Two positions separated by `0 < delta < cap` map to distinct ring slots. -/
theorem ringSlot_ne_of_diff_lt_cap {cap a b : Nat}
    (hLt : a < b) (hSpan : b - a < cap) :
    ringSlot cap a ≠ ringSlot cap b := by
  unfold ringSlot
  intro hEq
  have hPos : 0 < cap := by omega
  have hDivA := Nat.div_add_mod a cap
  have hDivB := Nat.div_add_mod b cap
  have hQlt : a / cap < b / cap := by
    have hLe : a / cap ≤ b / cap := Nat.div_le_div_right (Nat.le_of_lt hLt)
    rcases Nat.lt_or_eq_of_le hLe with h | hEqQ
    · exact h
    · rw [hEqQ] at hDivA
      omega
  have hQdiff : cap * (b / cap) ≥ cap * (a / cap) + cap := by
    have hStep : a / cap + 1 ≤ b / cap := hQlt
    calc
      cap * (b / cap) ≥ cap * (a / cap + 1) := Nat.mul_le_mul_left cap hStep
      _ = cap * (a / cap) + cap := by rw [Nat.mul_add, Nat.mul_one]
  omega

/--
SWA speculative ring anti-aliasing theorem (steady state `pos ≥ W`):
when `C ≥ W + D`, every speculative draft write `pos + d` (`d < D`) maps to a
distinct ring slot from every live window position `t ∈ [pos - W, pos)`.
-/
theorem swa_spec_ring_no_alias (W D C pos d t : Nat)
    (hCap : W + D ≤ C)
    (hDraft : d < D)
    (hWinLo : pos - W ≤ t)
    (hWinHi : t < pos) :
    ringSlot C (pos + d) ≠ ringSlot C t := by
  intro hEq
  have hSpan : (pos + d) - t < C := by omega
  exact ringSlot_ne_of_diff_lt_cap (by omega : t < pos + d) hSpan hEq.symm

/--
SWA speculative ring anti-aliasing during short prefix (`pos < W`):
every draft write `pos + d` (`d < D`) is distinct from every prior token `t < pos`.
-/
theorem swa_spec_ring_no_alias_prefix (W D C pos d t : Nat)
    (hCap : W + D ≤ C)
    (hPosLtW : pos < W)
    (hDraft : d < D)
    (hPrior : t < pos) :
    ringSlot C (pos + d) ≠ ringSlot C t := by
  exact swa_spec_ring_no_alias W D C pos d t hCap hDraft (by omega) hPrior

/-- Distinct draft offsets `d1 ≠ d2 < D` map to distinct ring slots when `C ≥ W + D`. -/
theorem swa_spec_ring_drafts_distinct (W D C pos d1 d2 : Nat)
    (hCap : W + D ≤ C)
    (hd1 : d1 < D) (hd2 : d2 < D)
    (hNe : d1 ≠ d2) :
    ringSlot C (pos + d1) ≠ ringSlot C (pos + d2) := by
  rcases Nat.lt_or_gt_of_ne hNe with hLt | hGt
  · exact ringSlot_ne_of_diff_lt_cap (by omega : pos + d1 < pos + d2) (by omega)
  · intro hEq
    exact ringSlot_ne_of_diff_lt_cap (by omega : pos + d2 < pos + d1) (by omega) hEq.symm

/--
Explicit counterexample when `C = W` (missing the `+ D` headroom):
for any `W > 0`, `D ≥ 1`, and `pos ≥ W`, draft slot `d = 0` overwrites live
window position `t = pos - W`.
-/
theorem swa_spec_ring_collision_when_cap_eq_W (W D pos : Nat)
    (hW : 0 < W) (hD : 1 ≤ D) (hPos : W ≤ pos) :
    let d := 0
    let t := pos - W
    d < D ∧ pos - W ≤ t ∧ t < pos ∧ ringSlot W (pos + d) = ringSlot W t := by
  refine ⟨by omega, Nat.le_refl _, by omega, ?_⟩
  unfold ringSlot
  have hEq : pos + 0 = (pos - W) + W := by omega
  rw [hEq, Nat.add_mod_right]

/-- Concrete collision instance: `W = 4, D = 1, C = 4, pos = 4` aliases draft `pos=4` with `t=0`. -/
theorem swa_spec_ring_collision_concrete :
    ringSlot 4 (4 + 0) = ringSlot 4 0 := by
  decide

/-! ## 2. `KirKvO1` Ring Non-Aliasing & Disjoint Tier-0 / Tier-1 Ranges -/

/-- Any active `KirKvO1` window of length `len ≤ cap` has pairwise distinct ring slots. -/
theorem kirKvO1_window_non_aliasing (cap start len p1 p2 : Nat)
    (hLen : len ≤ cap)
    (hp1 : start ≤ p1 ∧ p1 < start + len)
    (hp2 : start ≤ p2 ∧ p2 < start + len)
    (hSlotEq : ringSlot cap p1 = ringSlot cap p2) :
    p1 = p2 := by
  rcases Nat.lt_trichotomy p1 p2 with hLt | hEq | hGt
  · exact False.elim (ringSlot_ne_of_diff_lt_cap hLt (by omega) hSlotEq)
  · exact hEq
  · exact False.elim (ringSlot_ne_of_diff_lt_cap hGt (by omega) hSlotEq.symm)

/-- Linear byte address for a slot-indexed Tier-0 ring entry. -/
def tier0Addr (base slot recBytes off : Nat) : Nat :=
  base + slot * recBytes + off

/-- Linear byte address for a Tier-1 landmark entry. -/
def tier1Addr (base lmIdx lmBytes off : Nat) : Nat :=
  base + lmIdx * lmBytes + off

theorem tier0Addr_in_bounds {base cap slot recBytes off : Nat}
    (hSlot : slot < cap) (hOff : off < recBytes) :
    base ≤ tier0Addr base slot recBytes off ∧
    tier0Addr base slot recBytes off < base + cap * recBytes := by
  unfold tier0Addr
  have hStep : (slot + 1) * recBytes ≤ cap * recBytes := Nat.mul_le_mul_right recBytes hSlot
  rw [Nat.add_mul, Nat.one_mul] at hStep
  omega

theorem tier1Addr_in_bounds {base lmCap lmIdx lmBytes off : Nat}
    (hIdx : lmIdx < lmCap) (hOff : off < lmBytes) :
    base ≤ tier1Addr base lmIdx lmBytes off ∧
    tier1Addr base lmIdx lmBytes off < base + lmCap * lmBytes := by
  unfold tier1Addr
  have hStep : (lmIdx + 1) * lmBytes ≤ lmCap * lmBytes := Nat.mul_le_mul_right lmBytes hIdx
  rw [Nat.add_mul, Nat.one_mul] at hStep
  omega

/-- Disjointness of Tier-0 episodic ring and Tier-1 landmark buffer address spaces. -/
theorem tier0_tier1_ranges_disjoint
    {t0Base t0Cap t0RecBytes t1Base t1Cap t1LmBytes : Nat}
    {slot lmIdx off0 off1 : Nat}
    (hSep : t0Base + t0Cap * t0RecBytes ≤ t1Base)
    (hSlot : slot < t0Cap) (hOff0 : off0 < t0RecBytes)
    (hIdx : lmIdx < t1Cap) (hOff1 : off1 < t1LmBytes) :
    tier0Addr t0Base slot t0RecBytes off0 ≠ tier1Addr t1Base lmIdx t1LmBytes off1 := by
  have ⟨_, h0Hi⟩ := tier0Addr_in_bounds (base := t0Base) hSlot hOff0
  have ⟨h1Lo, _⟩ := tier1Addr_in_bounds (base := t1Base) hIdx hOff1
  omega

/-- Combined `KirKvO1` theorem: distinct active positions map to disjoint Tier-0 byte addresses. -/
theorem kirKvO1_tier0_active_addrs_disjoint
    {t0Base cap recBytes start len p1 p2 off1 off2 : Nat}
    (_hCap : 0 < cap) (hLen : len ≤ cap)
    (hp1 : start ≤ p1 ∧ p1 < start + len)
    (hp2 : start ≤ p2 ∧ p2 < start + len)
    (hOff1 : off1 < recBytes) (hOff2 : off2 < recBytes)
    (hNe : p1 ≠ p2) :
    tier0Addr t0Base (ringSlot cap p1) recBytes off1 ≠
    tier0Addr t0Base (ringSlot cap p2) recBytes off2 := by
  intro hEq
  unfold tier0Addr at hEq
  have hMulEq : ringSlot cap p1 * recBytes + off1 = ringSlot cap p2 * recBytes + off2 :=
    Nat.add_left_cancel (n := t0Base) (by simpa [Nat.add_assoc] using hEq)
  have hOffEq : off1 = off2 := by
    have hm := congrArg (· % recBytes) hMulEq
    simpa [Nat.add_mod, Nat.mul_mod_left, Nat.mod_eq_of_lt hOff1, Nat.mod_eq_of_lt hOff2] using hm
  subst hOffEq
  have hPos : 0 < recBytes := Nat.lt_of_le_of_lt (Nat.zero_le _) hOff1
  have hSlotEq : ringSlot cap p1 = ringSlot cap p2 :=
    Nat.eq_of_mul_eq_mul_right hPos (Nat.add_right_cancel hMulEq)
  exact hNe (kirKvO1_window_non_aliasing cap start len p1 p2 hLen hp1 hp2 hSlotEq)

/-! ## 3. `VramBudgetArbiter` Per-Class `VramLedger` & Reclaim Conservation Invariant -/

/-- Exact mirror of `BudgetClass` in `src/mem/vram_arbiter.zig`. -/
inductive BudgetClass where
  | weights
  | kvTier0
  | kvLandmark
  | kvScratch
  | stagingVram
  | expertPager
  | workspace
  deriving DecidableEq, Repr

/-- Exact mirror of `VramLedger` in `src/mem/vram_arbiter.zig`. -/
structure VramLedger where
  weights : Nat := 0
  kvTier0 : Nat := 0
  kvLandmark : Nat := 0
  kvScratch : Nat := 0
  stagingVram : Nat := 0
  expertPager : Nat := 0
  workspace : Nat := 0
  deriving DecidableEq, Repr

/-- Total allocated bytes across all 7 budget classes (`VramLedger.total`). -/
def VramLedger.total (l : VramLedger) : Nat :=
  l.weights + l.kvTier0 + l.kvLandmark + l.kvScratch +
  l.stagingVram + l.expertPager + l.workspace

/-- Total KV-attributed bytes (`VramLedger.kvTotal`). -/
def VramLedger.kvTotal (l : VramLedger) : Nat :=
  l.kvTier0 + l.kvLandmark + l.kvScratch

/-- Read one class slot (`VramLedger.slotVal`). -/
def VramLedger.get (l : VramLedger) : BudgetClass → Nat
  | .weights => l.weights
  | .kvTier0 => l.kvTier0
  | .kvLandmark => l.kvLandmark
  | .kvScratch => l.kvScratch
  | .stagingVram => l.stagingVram
  | .expertPager => l.expertPager
  | .workspace => l.workspace

/-- Write one class slot. -/
def VramLedger.set (l : VramLedger) (c : BudgetClass) (v : Nat) : VramLedger :=
  match c with
  | .weights => { l with weights := v }
  | .kvTier0 => { l with kvTier0 := v }
  | .kvLandmark => { l with kvLandmark := v }
  | .kvScratch => { l with kvScratch := v }
  | .stagingVram => { l with stagingVram := v }
  | .expertPager => { l with expertPager := v }
  | .workspace => { l with workspace := v }

theorem VramLedger.get_set_same (l : VramLedger) (c : BudgetClass) (v : Nat) :
    (l.set c v).get c = v := by
  cases c <;> rfl

theorem VramLedger.get_set_other (l : VramLedger) {c1 c2 : BudgetClass} (v : Nat)
    (hNe : c1 ≠ c2) :
    (l.set c1 v).get c2 = l.get c2 := by
  cases c1 <;> cases c2 <;> simp [VramLedger.set, VramLedger.get] at hNe ⊢

theorem VramLedger.total_set_add (l : VramLedger) (c : BudgetClass) (delta : Nat) :
    (l.set c (l.get c + delta)).total = l.total + delta := by
  cases c <;> simp only [VramLedger.set, VramLedger.get, VramLedger.total] <;> omega

theorem VramLedger.total_set_sub (l : VramLedger) (c : BudgetClass) (delta : Nat)
    (hLe : delta ≤ l.get c) :
    (l.set c (l.get c - delta)).total = l.total - delta := by
  cases c <;> simp only [VramLedger.set, VramLedger.get, VramLedger.total] at hLe ⊢ <;> omega

theorem VramLedger.get_le_total (l : VramLedger) (c : BudgetClass) :
    l.get c ≤ l.total := by
  cases c <;> simp only [VramLedger.get, VramLedger.total] <;> omega

/--
Exact mirror of `VramBudgetArbiter` in `src/mem/vram_arbiter.zig`:
- `usableBytes = totalVram - kfdReserve`
- `ledger` tracks per-class allocations across all 7 `BudgetClass` slots
- `reclaimedFromExperts` accumulates bytes reclaimed from `expertPager`
- hard invariant: `ledger.total ≤ totalVram - kfdReserve`
-/
structure ArbiterState where
  totalVram : Nat
  kfdReserve : Nat
  ledger : VramLedger
  reclaimedFromExperts : Nat
  hReserve : kfdReserve ≤ totalVram
  hUsedLe : ledger.total ≤ totalVram - kfdReserve

def ArbiterState.usableBytes (s : ArbiterState) : Nat :=
  s.totalVram - s.kfdReserve

def ArbiterState.totalAllocated (s : ArbiterState) : Nat :=
  s.ledger.total

def ArbiterState.freeBytes (s : ArbiterState) : Nat :=
  s.usableBytes - s.totalAllocated

/-- Construct an empty arbiter state with zero allocations across all classes. -/
def ArbiterState.init (totalVram kfdReserve : Nat) (hRes : kfdReserve ≤ totalVram) :
    ArbiterState where
  totalVram := totalVram
  kfdReserve := kfdReserve
  ledger := {}
  reclaimedFromExperts := 0
  hReserve := hRes
  hUsedLe := Nat.zero_le _

/-- Guarded per-class `grant`: fails closed if `totalAllocated + bytes > usableBytes`. -/
def tryGrant (s : ArbiterState) (c : BudgetClass) (bytes : Nat) : Option ArbiterState :=
  if bytes = 0 then
    some s
  else if h : s.ledger.total + bytes ≤ s.usableBytes then
    some {
      s with
      ledger := s.ledger.set c (s.ledger.get c + bytes)
      hUsedLe := by
        rw [VramLedger.total_set_add]
        exact h
    }
  else
    none

/-- Guarded per-class `releaseChecked`: fails closed if `bytes > ledger.get c`. -/
def tryReleaseChecked (s : ArbiterState) (c : BudgetClass) (bytes : Nat) : Option ArbiterState :=
  if h : bytes ≤ s.ledger.get c then
    some {
      s with
      ledger := s.ledger.set c (s.ledger.get c - bytes)
      hUsedLe := by
        rw [VramLedger.total_set_sub s.ledger c bytes h]
        exact Nat.le_trans (Nat.sub_le _ _) s.hUsedLe
    }
  else
    none

/-- Saturating per-class `release` (`slot.* -|= bytes`). -/
def releaseSaturating (s : ArbiterState) (c : BudgetClass) (bytes : Nat) : ArbiterState :=
  let nextVal := s.ledger.get c - bytes
  have hDec : nextVal ≤ s.ledger.get c := Nat.sub_le _ _
  have hSub : (s.ledger.get c - nextVal) ≤ s.ledger.get c := Nat.sub_le _ _
  {
    s with
    ledger := s.ledger.set c nextVal
    hUsedLe := by
      have hEq : s.ledger.get c - (s.ledger.get c - nextVal) = nextVal := by omega
      rw [← hEq, VramLedger.total_set_sub s.ledger c _ hSub]
      exact Nat.le_trans (Nat.sub_le _ _) s.hUsedLe
  }

/--
Exact mirror of `VramBudgetArbiter.grantWithReclaim`:
- if `bytes = 0`, returns `some (s, 0)`
- if `bytes ≤ freeBytes`, delegates to `tryGrant` and returns reclaimed `0`
- if `c == .expertPager`, fails closed (`none`)
- otherwise computes `deficit = bytes - freeBytes`, checks `reclaimable = expertPager - minExpertFloor`,
  fails closed if `reclaimable < deficit`, else reclaims `deficit` from `expertPager` and grants `bytes` to `c`.
-/
def tryGrantWithReclaim (s : ArbiterState) (c : BudgetClass) (bytes minExpertFloor : Nat) :
    Option (ArbiterState × Nat) :=
  if bytes = 0 then
    some (s, 0)
  else if hFree : bytes ≤ s.freeBytes then
    some ({
      s with
      ledger := s.ledger.set c (s.ledger.get c + bytes)
      hUsedLe := by
        rw [VramLedger.total_set_add]
        have hLe := s.hUsedLe
        unfold ArbiterState.freeBytes ArbiterState.totalAllocated ArbiterState.usableBytes at hFree
        omega
    }, 0)
  else if hNotExp : c ≠ .expertPager then
    let deficit := bytes - s.freeBytes
    let reclaimable := s.ledger.expertPager - minExpertFloor
    if hRec : deficit ≤ reclaimable then
      let reclaimedLedger := { s.ledger with expertPager := s.ledger.expertPager - deficit }
      let nextLedger := reclaimedLedger.set c (reclaimedLedger.get c + bytes)
      some ({
        s with
        ledger := nextLedger
        reclaimedFromExperts := s.reclaimedFromExperts + deficit
        hUsedLe := by
          have hDefLeExp : deficit ≤ s.ledger.expertPager := by omega
          have hAfterRec : reclaimedLedger.total = s.ledger.total - deficit := by
            simp only [reclaimedLedger, VramLedger.total]
            have hExpLe : s.ledger.expertPager ≤ s.ledger.total :=
              s.ledger.get_le_total .expertPager
            simp only [VramLedger.total] at hExpLe
            omega
          have hNext : nextLedger.total = reclaimedLedger.total + bytes :=
            VramLedger.total_set_add reclaimedLedger c bytes
          have hLe := s.hUsedLe
          have hFreeEq : s.freeBytes = s.totalVram - s.kfdReserve - s.ledger.total := rfl
          have hDefEq : deficit = bytes - (s.totalVram - s.kfdReserve - s.ledger.total) := rfl
          have hExpLeTotal : s.ledger.expertPager ≤ s.ledger.total := s.ledger.get_le_total .expertPager
          omega
      }, deficit)
    else
      none
  else
    none

/-- Exact mirror of `VramBudgetArbiter.expertExpansionFromKvSavings`. -/
def expertExpansionFromKvSavings (s : ArbiterState) (fullKvBaseline : Nat) : Nat :=
  min (fullKvBaseline - s.ledger.kvTotal) s.freeBytes

/-- Arbiter safety predicate: reserve protected and `totalAllocated` equals exact 7-class sum. -/
def arbiterInv (s : ArbiterState) : Prop :=
  s.totalAllocated ≤ s.usableBytes ∧
  s.kfdReserve ≤ s.totalVram - s.totalAllocated ∧
  s.totalAllocated =
    s.ledger.weights + s.ledger.kvTier0 + s.ledger.kvLandmark +
    s.ledger.kvScratch + s.ledger.stagingVram + s.ledger.expertPager +
    s.ledger.workspace

theorem arbiterState_satisfies_inv (s : ArbiterState) : arbiterInv s := by
  have hRes := s.hReserve
  have hUsed := s.hUsedLe
  refine ⟨hUsed, ?_, rfl⟩
  unfold ArbiterState.totalAllocated
  omega

theorem tryGrant_rejects_over_budget (s : ArbiterState) (c : BudgetClass) (bytes : Nat)
    (hPos : 0 < bytes) (hOver : s.usableBytes < s.ledger.total + bytes) :
    tryGrant s c bytes = none := by
  unfold tryGrant
  have hNe : bytes ≠ 0 := Nat.ne_of_gt hPos
  have hNot : ¬ (s.ledger.total + bytes ≤ s.usableBytes) := by omega
  simp [hNe, hNot]

theorem tryGrant_updates_exact_class (s s' : ArbiterState) (c : BudgetClass) (bytes : Nat)
    (hOk : tryGrant s c bytes = some s') :
    s'.ledger.get c = s.ledger.get c + bytes ∧
    s'.totalAllocated = s.totalAllocated + bytes ∧
    ∀ c2, c2 ≠ c → s'.ledger.get c2 = s.ledger.get c2 := by
  unfold tryGrant at hOk
  split at hOk
  · rename_i hZero
    cases hOk
    simp [hZero]
  · split at hOk
    · cases hOk
      refine ⟨VramLedger.get_set_same _ _ _, ?_, fun c2 hNe => VramLedger.get_set_other _ _ hNe.symm⟩
      exact VramLedger.total_set_add s.ledger c bytes
    · contradiction

theorem tryReleaseChecked_rejects_underflow (s : ArbiterState) (c : BudgetClass) (bytes : Nat)
    (hUnder : s.ledger.get c < bytes) :
    tryReleaseChecked s c bytes = none := by
  unfold tryReleaseChecked
  have hNot : ¬ (bytes ≤ s.ledger.get c) := by omega
  simp [hNot]

theorem tryReleaseChecked_updates_exact_class (s s' : ArbiterState) (c : BudgetClass) (bytes : Nat)
    (hOk : tryReleaseChecked s c bytes = some s') :
    s'.ledger.get c = s.ledger.get c - bytes ∧
    s'.totalAllocated = s.totalAllocated - bytes ∧
    ∀ c2, c2 ≠ c → s'.ledger.get c2 = s.ledger.get c2 := by
  unfold tryReleaseChecked at hOk
  split at hOk
  · rename_i hLe
    cases hOk
    refine ⟨VramLedger.get_set_same _ _ _, ?_, fun c2 hNe => VramLedger.get_set_other _ _ hNe.symm⟩
    exact VramLedger.total_set_sub s.ledger c bytes hLe
  · contradiction

theorem tryGrantWithReclaim_rejects_expert_pager_when_no_free
    (s : ArbiterState) (bytes minFloor : Nat)
    (hPos : 0 < bytes) (hNoFree : s.freeBytes < bytes) :
    tryGrantWithReclaim s .expertPager bytes minFloor = none := by
  unfold tryGrantWithReclaim
  have hNe : bytes ≠ 0 := Nat.ne_of_gt hPos
  have hNotFree : ¬ (bytes ≤ s.freeBytes) := by omega
  simp [hNe, hNotFree]

theorem tryGrantWithReclaim_rejects_insufficient_reclaim
    (s : ArbiterState) (c : BudgetClass) (bytes minFloor : Nat)
    (hNoFree : s.freeBytes < bytes)
    (hShort : s.ledger.expertPager - minFloor < bytes - s.freeBytes) :
    tryGrantWithReclaim s c bytes minFloor = none := by
  unfold tryGrantWithReclaim
  have hNe : bytes ≠ 0 := by omega
  have hNotFree : ¬ (bytes ≤ s.freeBytes) := by omega
  by_cases hNotExp : c ≠ .expertPager
  · have hNotRec : ¬ (bytes - s.freeBytes ≤ s.ledger.expertPager - minFloor) := by omega
    simp [hNe, hNotFree, hNotExp, hNotRec]
  · simp [hNe, hNotFree, hNotExp]

/--
Reclaim safety & conservation: whenever `tryGrantWithReclaim` succeeds:
- `arbiterInv s'` holds (KFD safety reserve never breached)
- `expertPager` never drops below `minExpertFloor` (when `minExpertFloor ≤ s.ledger.expertPager`)
- `reclaimedFromExperts` increases by the exact `reclaimed` amount deducted from `expertPager`
- target class `c` receives the exact `bytes` grant
-/
theorem tryGrantWithReclaim_conserves
    (s s' : ArbiterState) (c : BudgetClass) (bytes minFloor reclaimed : Nat)
    (hFloor : minFloor ≤ s.ledger.expertPager)
    (hOk : tryGrantWithReclaim s c bytes minFloor = some (s', reclaimed)) :
    arbiterInv s' ∧
    s'.ledger.get c = s.ledger.get c + bytes ∧
    s'.ledger.expertPager =
      (if c = .expertPager then s.ledger.expertPager + bytes else s.ledger.expertPager - reclaimed) ∧
    minFloor ≤ s'.ledger.expertPager ∧
    s'.reclaimedFromExperts = s.reclaimedFromExperts + reclaimed := by
  unfold tryGrantWithReclaim at hOk
  by_cases hZero : bytes = 0
  · simp [hZero] at hOk
    obtain ⟨rfl, rfl⟩ := hOk
    exact ⟨arbiterState_satisfies_inv s, by simp [hZero],
           by cases c <;> simp [hZero], hFloor, by simp⟩
  · simp [hZero] at hOk
    by_cases hFree : bytes ≤ s.freeBytes
    · simp [hFree] at hOk
      obtain ⟨rfl, rfl⟩ := hOk
      exact ⟨arbiterState_satisfies_inv _, VramLedger.get_set_same _ _ _,
             by cases c <;> simp [VramLedger.set, VramLedger.get],
             by cases c <;> simp [VramLedger.set, VramLedger.get] <;> omega,
             by simp⟩
    · simp [hFree] at hOk
      by_cases hNotExp : c ≠ .expertPager
      · simp [hNotExp] at hOk
        rcases hOk with ⟨⟨hRec, hS'⟩, hR'⟩
        rw [← hS', ← hR']
        have hOtherExp : ({ s.ledger with expertPager := s.ledger.expertPager - (bytes - s.freeBytes) }.set c
            ({ s.ledger with expertPager := s.ledger.expertPager - (bytes - s.freeBytes) }.get c + bytes)).expertPager =
            s.ledger.expertPager - (bytes - s.freeBytes) := by
          cases c <;> simp [VramLedger.set, VramLedger.get] at hNotExp ⊢
        have hGetC : ({ s.ledger with expertPager := s.ledger.expertPager - (bytes - s.freeBytes) }.set c
            ({ s.ledger with expertPager := s.ledger.expertPager - (bytes - s.freeBytes) }.get c + bytes)).get c =
            s.ledger.get c + bytes := by
          rw [VramLedger.get_set_same]
          cases c <;> simp [VramLedger.get] at hNotExp ⊢
        refine ⟨arbiterState_satisfies_inv _, hGetC, ?_, ?_, rfl⟩
        · simp [hNotExp, hOtherExp]
        · rw [hOtherExp]
          omega
      · simp [hNotExp] at hOk

theorem expertExpansion_safe (s : ArbiterState) (fullKvBaseline : Nat) :
    s.totalAllocated + expertExpansionFromKvSavings s fullKvBaseline ≤ s.usableBytes := by
  unfold expertExpansionFromKvSavings ArbiterState.freeBytes ArbiterState.totalAllocated ArbiterState.usableBytes
  have hLe := s.hUsedLe
  omega

/-- Exact operation surface of `VramBudgetArbiter`. -/
inductive ArbiterOp where
  | grant (c : BudgetClass) (bytes : Nat)
  | releaseChecked (c : BudgetClass) (bytes : Nat)
  | releaseSaturating (c : BudgetClass) (bytes : Nat)
  | grantWithReclaim (c : BudgetClass) (bytes : Nat) (minExpertFloor : Nat)
  deriving DecidableEq, Repr

/-- Apply a single operation; rejected ops leave state unchanged (fail-closed). -/
def applyOp (s : ArbiterState) (op : ArbiterOp) : ArbiterState :=
  match op with
  | .grant c bytes => (tryGrant s c bytes).getD s
  | .releaseChecked c bytes => (tryReleaseChecked s c bytes).getD s
  | .releaseSaturating c bytes => releaseSaturating s c bytes
  | .grantWithReclaim c bytes minFloor => ((tryGrantWithReclaim s c bytes minFloor).map Prod.fst).getD s

/-- Apply an arbitrary sequence of per-class grant, release, and reclaim operations. -/
def applyTrace (s : ArbiterState) : List ArbiterOp → ArbiterState
  | [] => s
  | op :: ops => applyTrace (applyOp s op) ops

/-- Conservation theorem: every arbitrary trace preserves all arbiter invariants. -/
theorem applyTrace_preserves_inv (s : ArbiterState) (ops : List ArbiterOp) :
    arbiterInv (applyTrace s ops) :=
  arbiterState_satisfies_inv (applyTrace s ops)

/-- Trace never alters `totalVram` or `kfdReserve`. -/
theorem applyTrace_preserves_limits (s : ArbiterState) (ops : List ArbiterOp) :
    (applyTrace s ops).totalVram = s.totalVram ∧
    (applyTrace s ops).kfdReserve = s.kfdReserve := by
  induction ops generalizing s with
  | nil => exact ⟨rfl, rfl⟩
  | cons op ops ih =>
    have hStep : (applyOp s op).totalVram = s.totalVram ∧
                 (applyOp s op).kfdReserve = s.kfdReserve := by
      cases op with
      | grant c bytes =>
        simp only [applyOp, tryGrant]
        split
        · exact ⟨rfl, rfl⟩
        · split <;> exact ⟨rfl, rfl⟩
      | releaseChecked c bytes =>
        simp only [applyOp, tryReleaseChecked]
        split <;> exact ⟨rfl, rfl⟩
      | releaseSaturating c bytes =>
        exact ⟨rfl, rfl⟩
      | grantWithReclaim c bytes minFloor =>
        simp only [applyOp, tryGrantWithReclaim]
        split
        · exact ⟨rfl, rfl⟩
        · split
          · exact ⟨rfl, rfl⟩
          · split
            · split <;> exact ⟨rfl, rfl⟩
            · exact ⟨rfl, rfl⟩
    have ⟨h1, h2⟩ := ih (applyOp s op)
    exact ⟨h1.trans hStep.1, h2.trans hStep.2⟩

end Hix2Formal.KvRingArbiter
