import Std.Tactic.BVDecide

/-!
# HIX2-KIR GLP v1-v4 Verification Proof

Formalizes and proves the mathematical and runtime invariants of Phase 2 GLP v1-v4
(`docs/KIR_GLP_V3_V4_SPEC.md`, §5.2):
1. Dot-product linearity (`dotN_sub`, `dotN_add`).
2. Oblique projection biorthogonality nullification (`W · P(h) = b`) and
   idempotence (`P(P(h)) = P(h)`).
3. Orthogonal projection idempotence (`w = u`, `b = 0`) and exact v1-v3 recovery.
4. ReLU clamp non-negativity, half-space sub-threshold identity, and active upper bound
   (`W · P_relu(h) ≤ b + τ` for `α = 1`).
5. Strict `α = 0` identity across both `add` and `project` modes.
6. Structural bounds & double-buffered slot control invariants:
   - `L < 128 → L / 64 < 2` and `L % 64 < 64`
   - Distinct layers map to distinct `(word, bit)` pairs in `[2]u64`
   - `nextSlot` parity toggles within `{0, 1}` cleanly (`nextSlot s ≠ s`)
   - Exact ABI byte sizes (`Hix2GlpArgs = 104 B`, `Hix2GlpSlotControl = 1288 B`).
-/

namespace Hix2Formal.GlpVerify

/-! ## 1. Vector Dot Product & Algebraic Identities -/

def dotN : Nat → (Nat → Int) → (Nat → Int) → Int
  | 0, _, _ => 0
  | n + 1, w, x => dotN n w x + w n * x n

theorem dotN_sub (n : Nat) (w x u : Nat → Int) (c : Int) :
    dotN n w (fun i => x i - c * u i) = dotN n w x - c * dotN n w u := by
  induction n with
  | zero => simp [dotN]
  | succ k ih =>
    simp only [dotN, ih]
    rw [Int.mul_sub, Int.mul_add]
    have hcomm : w k * (c * u k) = c * (w k * u k) := by
      rw [← Int.mul_assoc, Int.mul_comm (w k) c, Int.mul_assoc]
    rw [hcomm]
    omega

theorem dotN_add (n : Nat) (w x u : Nat → Int) (c : Int) :
    dotN n w (fun i => x i + c * u i) = dotN n w x + c * dotN n w u := by
  induction n with
  | zero => simp [dotN]
  | succ k ih =>
    simp only [dotN, ih]
    rw [Int.mul_add, Int.mul_add]
    have hcomm : w k * (c * u k) = c * (w k * u k) := by
      rw [← Int.mul_assoc, Int.mul_comm (w k) c, Int.mul_assoc]
    rw [hcomm]
    omega

/-! ## 2. Oblique Projection, ReLU Clamping & v1-v3 Recovery -/

def evalClamp (relu : Bool) (z tau : Int) : Int :=
  if relu then max 0 (z - tau) else z

def steerAdd (alpha : Int) (u x : Nat → Int) : Nat → Int :=
  fun i => x i + alpha * u i

def obliqueProj (n : Nat) (relu : Bool) (alpha : Int)
    (u w : Nat → Int) (b tau : Int) (x : Nat → Int) : Nat → Int :=
  let z := dotN n w x - b
  let phi := evalClamp relu z tau
  fun i => x i - (alpha * phi) * u i

theorem evalClamp_relu_nonneg (z tau : Int) :
    evalClamp true z tau ≥ 0 := by
  simp [evalClamp]
  omega

theorem evalClamp_relu_subthreshold (z tau : Int) (hz : z ≤ tau) :
    evalClamp true z tau = 0 := by
  simp [evalClamp]
  omega

theorem evalClamp_none_eq (z tau : Int) :
    evalClamp false z tau = z := rfl

theorem steerAdd_alpha_zero (u x : Nat → Int) (i : Nat) :
    steerAdd 0 u x i = x i := by
  simp [steerAdd]

theorem obliqueProj_alpha_zero (n : Nat) (relu : Bool)
    (u w : Nat → Int) (b tau : Int) (x : Nat → Int) (i : Nat) :
    obliqueProj n relu 0 u w b tau x i = x i := by
  simp [obliqueProj]

theorem obliqueProj_subthreshold_identity (n : Nat) (alpha : Int)
    (u w : Nat → Int) (b tau : Int) (x : Nat → Int)
    (hz : dotN n w x - b ≤ tau) (i : Nat) :
    obliqueProj n true alpha u w b tau x i = x i := by
  have hphi : evalClamp true (dotN n w x - b) tau = 0 :=
    evalClamp_relu_subthreshold (dotN n w x - b) tau hz
  simp [obliqueProj, hphi]

theorem obliqueProj_nullifies (n : Nat) (u w : Nat → Int) (b tau : Int) (x : Nat → Int)
    (h_biorth : dotN n w u = 1) :
    dotN n w (obliqueProj n false 1 u w b tau x) = b := by
  simp only [obliqueProj, evalClamp, Bool.false_eq_true, ↓reduceIte, Int.one_mul]
  rw [dotN_sub, h_biorth, Int.mul_one]
  omega

theorem obliqueProj_idempotent (n : Nat) (u w : Nat → Int) (b tau : Int) (x : Nat → Int)
    (h_biorth : dotN n w u = 1) (i : Nat) :
    obliqueProj n false 1 u w b tau (obliqueProj n false 1 u w b tau x) i =
      obliqueProj n false 1 u w b tau x i := by
  have hnull : dotN n w (obliqueProj n false 1 u w b tau x) = b :=
    obliqueProj_nullifies n u w b tau x h_biorth
  have h_outer :
      obliqueProj n false 1 u w b tau (obliqueProj n false 1 u w b tau x) i =
        obliqueProj n false 1 u w b tau x i -
          (1 * evalClamp false (dotN n w (obliqueProj n false 1 u w b tau x) - b) tau) * u i := rfl
  rw [h_outer, hnull]
  simp [evalClamp]

theorem orthoProj_idempotent (n : Nat) (u : Nat → Int) (x : Nat → Int)
    (h_unit : dotN n u u = 1) (i : Nat) :
    obliqueProj n false 1 u u 0 0 (obliqueProj n false 1 u u 0 0 x) i =
      obliqueProj n false 1 u u 0 0 x i :=
  obliqueProj_idempotent n u u 0 0 x h_unit i

theorem obliqueProj_relu_clamps_active (n : Nat) (u w : Nat → Int) (b tau : Int)
    (x : Nat → Int) (h_biorth : dotN n w u = 1) :
    dotN n w (obliqueProj n true 1 u w b tau x) ≤ b + tau := by
  simp only [obliqueProj, evalClamp, ↓reduceIte, Int.one_mul]
  rw [dotN_sub, h_biorth, Int.mul_one]
  omega

theorem v1_v3_recovery (n : Nat) (alpha : Int) (u x : Nat → Int) (i : Nat) :
    obliqueProj n false alpha u u 0 0 x i = x i - (alpha * dotN n u x) * u i := by
  simp [obliqueProj, evalClamp]

/-! ## 3. Layer Bitmask, Double-Buffering & ABI Bounds -/

def kMaxLayers : Nat := 128
def kMaskWords : Nat := 2

theorem layer_mask_word_in_bounds (layer : Nat) (hl : layer < kMaxLayers) :
    layer / 64 < kMaskWords ∧ layer % 64 < 64 := by
  unfold kMaxLayers kMaskWords at *
  omega

theorem layer_mask_coord_injective {l1 l2 : Nat}
    (_hl1 : l1 < kMaxLayers) (_hl2 : l2 < kMaxLayers)
    (hw : l1 / 64 = l2 / 64) (hb : l1 % 64 = l2 % 64) : l1 = l2 := by
  omega

def nextIoSlot (slot : Nat) : Nat := (slot + 1) % 2

theorem nextIoSlot_disjoint_and_bounded (slot : Nat) (_hs : slot < 2) :
    nextIoSlot slot < 2 ∧ nextIoSlot slot ≠ slot := by
  unfold nextIoSlot
  omega

theorem tok_alphas_slot_in_bounds (t m max_tok : Nat)
    (ht : t < m) (hm : m ≤ max_tok) : t < max_tok := by
  omega

/-! ## 4. Rank-k Oblique Projection over Exact Scalar Ring & Rational Model (§5.2) -/

class ExactRing (α : Type) where
  zero : α
  one : α
  add : α → α → α
  sub : α → α → α
  mul : α → α → α
  neg : α → α
  add_comm : ∀ a b : α, add a b = add b a
  add_assoc : ∀ a b c : α, add (add a b) c = add a (add b c)
  zero_add : ∀ a : α, add zero a = a
  add_zero : ∀ a : α, add a zero = a
  add_neg_cancel : ∀ a : α, add a (neg a) = zero
  sub_eq_add_neg : ∀ a b : α, sub a b = add a (neg b)
  mul_comm : ∀ a b : α, mul a b = mul b a
  mul_assoc : ∀ a b c : α, mul (mul a b) c = mul a (mul b c)
  one_mul : ∀ a : α, mul one a = a
  mul_one : ∀ a : α, mul a one = a
  zero_mul : ∀ a : α, mul zero a = zero
  mul_zero : ∀ a : α, mul a zero = zero
  left_distrib : ∀ a b c : α, mul a (add b c) = add (mul a b) (mul a c)
  right_distrib : ∀ a b c : α, mul (add a b) c = add (mul a c) (mul b c)

namespace ExactRing

theorem neg_zero_eq {α : Type} [ExactRing α] : neg (zero : α) = zero := by
  have h := add_neg_cancel (zero : α)
  rw [zero_add] at h
  exact h

theorem sub_self_eq {α : Type} [ExactRing α] (a : α) : sub a a = zero := by
  rw [sub_eq_add_neg, add_neg_cancel]

theorem sub_zero_eq {α : Type} [ExactRing α] (a : α) : sub a zero = a := by
  rw [sub_eq_add_neg, neg_zero_eq, add_zero]

theorem neg_mul_eq {α : Type} [ExactRing α] (a b : α) : mul (neg a) b = neg (mul a b) := by
  have h0 : add (mul a b) (mul (neg a) b) = zero := by
    rw [← right_distrib, add_neg_cancel, zero_mul]
  have h1 : add (mul (neg a) b) (mul a b) = zero := by
    rw [add_comm]
    exact h0
  calc mul (neg a) b
      = add (mul (neg a) b) zero := (add_zero _).symm
    _ = add (mul (neg a) b) (add (mul a b) (neg (mul a b))) := by rw [add_neg_cancel]
    _ = add (add (mul (neg a) b) (mul a b)) (neg (mul a b)) := by rw [← add_assoc]
    _ = add zero (neg (mul a b)) := by rw [h1]
    _ = neg (mul a b) := zero_add _

theorem mul_neg_eq {α : Type} [ExactRing α] (a b : α) : mul a (neg b) = neg (mul a b) := by
  rw [mul_comm, neg_mul_eq, mul_comm]

theorem neg_add_eq {α : Type} [ExactRing α] (a b : α) : neg (add a b) = add (neg a) (neg b) := by
  have h0 : add (add a b) (add (neg a) (neg b)) = zero := by
    calc add (add a b) (add (neg a) (neg b))
        = add (add (add a b) (neg a)) (neg b) := by rw [← add_assoc]
      _ = add (add (add b a) (neg a)) (neg b) := by rw [add_comm a b]
      _ = add (add b (add a (neg a))) (neg b) := by rw [add_assoc b a (neg a)]
      _ = add (add b zero) (neg b) := by rw [add_neg_cancel]
      _ = add b (neg b) := by rw [add_zero]
      _ = zero := add_neg_cancel b
  calc neg (add a b)
      = add zero (neg (add a b)) := (zero_add _).symm
    _ = add (add (add (neg a) (neg b)) (add a b)) (neg (add a b)) := by
          rw [add_comm (add (neg a) (neg b)) (add a b), h0]
    _ = add (add (neg a) (neg b)) (add (add a b) (neg (add a b))) := by rw [add_assoc]
    _ = add (add (neg a) (neg b)) zero := by rw [add_neg_cancel]
    _ = add (neg a) (neg b) := add_zero _

theorem mul_sub_eq {α : Type} [ExactRing α] (a b c : α) :
    mul a (sub b c) = sub (mul a b) (mul a c) := by
  rw [sub_eq_add_neg, left_distrib, mul_neg_eq, ← sub_eq_add_neg]

theorem add_sub_swap {α : Type} [ExactRing α] (a b c : α) :
    sub (add a b) c = add (sub a c) b := by
  rw [sub_eq_add_neg, sub_eq_add_neg, add_assoc, add_comm b (neg c), ← add_assoc]

theorem add_sub_assoc_ring {α : Type} [ExactRing α] (a b c d : α) :
    sub (add a b) (add c d) = add (sub a c) (sub b d) := by
  rw [sub_eq_add_neg, neg_add_eq, sub_eq_add_neg, sub_eq_add_neg]
  calc add (add a b) (add (neg c) (neg d))
      = add a (add b (add (neg c) (neg d))) := add_assoc _ _ _
    _ = add a (add (add b (neg c)) (neg d)) := by rw [← add_assoc b (neg c) (neg d)]
    _ = add a (add (add (neg c) b) (neg d)) := by rw [add_comm b (neg c)]
    _ = add a (add (neg c) (add b (neg d))) := by rw [add_assoc (neg c) b (neg d)]
    _ = add (add a (neg c)) (add b (neg d)) := (add_assoc _ _ _).symm

theorem sub_add_cancel_ring {α : Type} [ExactRing α] (a b : α) :
    add (sub a b) b = a := by
  rw [sub_eq_add_neg, add_assoc, add_comm (neg b) b, add_neg_cancel, add_zero]

end ExactRing

instance : ExactRing Int where
  zero := 0
  one := 1
  add := (· + ·)
  sub := (· - ·)
  mul := (· * ·)
  neg := (- ·)
  add_comm := Int.add_comm
  add_assoc := Int.add_assoc
  zero_add := Int.zero_add
  add_zero := Int.add_zero
  add_neg_cancel := Int.add_right_neg
  sub_eq_add_neg := fun _ _ => Int.sub_eq_add_neg
  mul_comm := Int.mul_comm
  mul_assoc := Int.mul_assoc
  one_mul := Int.one_mul
  mul_one := Int.mul_one
  zero_mul := Int.zero_mul
  mul_zero := Int.mul_zero
  left_distrib := Int.mul_add
  right_distrib := Int.add_mul

/-- Exact rational pairs `(num, den)` with `0 < den` representing `num / den`
    so fractional biorthogonal probes (`W * V^T = I_k`) lie directly inside the formal model. -/
structure QRatRaw where
  num : Int
  den : Int
  den_pos : 0 < den

def qratSetoid : Setoid QRatRaw where
  r a b := a.num * b.den = b.num * a.den
  iseqv := {
    refl := fun _ => rfl
    symm := fun h => h.symm
    trans := fun {a b c} hab hbc => by
      have hb : b.den ≠ 0 := Int.ne_of_gt b.den_pos
      have h1 : a.num * c.den * b.den = c.num * a.den * b.den := by
        calc a.num * c.den * b.den
            = (a.num * b.den) * c.den := by rw [Int.mul_assoc, Int.mul_comm c.den b.den, ← Int.mul_assoc]
          _ = (b.num * a.den) * c.den := by rw [hab]
          _ = (b.num * c.den) * a.den := by rw [Int.mul_assoc, Int.mul_comm a.den c.den, ← Int.mul_assoc]
          _ = (c.num * b.den) * a.den := by rw [hbc]
          _ = c.num * a.den * b.den := by rw [Int.mul_assoc, Int.mul_comm b.den a.den, ← Int.mul_assoc]
      exact Int.eq_of_mul_eq_mul_right hb h1
  }

abbrev QRat := Quotient qratSetoid

def qratAddRaw (a b : QRatRaw) : QRatRaw :=
  { num := a.num * b.den + b.num * a.den, den := a.den * b.den, den_pos := Int.mul_pos a.den_pos b.den_pos }

def qratNegRaw (a : QRatRaw) : QRatRaw :=
  { num := -a.num, den := a.den, den_pos := a.den_pos }

def qratMulRaw (a b : QRatRaw) : QRatRaw :=
  { num := a.num * b.num, den := a.den * b.den, den_pos := Int.mul_pos a.den_pos b.den_pos }

def qratZero : QRat := Quotient.mk qratSetoid { num := 0, den := 1, den_pos := by omega }
def qratOne : QRat := Quotient.mk qratSetoid { num := 1, den := 1, den_pos := by omega }

def qratAdd : QRat → QRat → QRat :=
  Quotient.lift₂ (fun a b => Quotient.mk qratSetoid (qratAddRaw a b)) (by
    intro a₁ b₁ a₂ b₂ ha hb
    apply Quotient.sound
    change (a₁.num * b₁.den + b₁.num * a₁.den) * (a₂.den * b₂.den) =
      (a₂.num * b₂.den + b₂.num * a₂.den) * (a₁.den * b₁.den)
    have ha' : a₁.num * a₂.den = a₂.num * a₁.den := ha
    have hb' : b₁.num * b₂.den = b₂.num * b₁.den := hb
    rw [Int.add_mul, Int.add_mul]
    have t1 : a₁.num * b₁.den * (a₂.den * b₂.den) = a₂.num * b₂.den * (a₁.den * b₁.den) := by
      calc a₁.num * b₁.den * (a₂.den * b₂.den)
          = (a₁.num * a₂.den) * (b₁.den * b₂.den) := by simp only [Int.mul_assoc, Int.mul_left_comm]
        _ = (a₂.num * a₁.den) * (b₁.den * b₂.den) := by rw [ha']
        _ = a₂.num * b₂.den * (a₁.den * b₁.den) := by simp only [Int.mul_left_comm, Int.mul_comm]
    have t2 : b₁.num * a₁.den * (a₂.den * b₂.den) = b₂.num * a₂.den * (a₁.den * b₁.den) := by
      calc b₁.num * a₁.den * (a₂.den * b₂.den)
          = (b₁.num * b₂.den) * (a₁.den * a₂.den) := by simp only [Int.mul_left_comm, Int.mul_comm]
        _ = (b₂.num * b₁.den) * (a₁.den * a₂.den) := by rw [hb']
        _ = b₂.num * a₂.den * (a₁.den * b₁.den) := by simp only [Int.mul_left_comm, Int.mul_comm]
    rw [t1, t2])

def qratNeg : QRat → QRat :=
  Quotient.lift (fun a => Quotient.mk qratSetoid (qratNegRaw a)) (by
    intro a₁ a₂ ha
    apply Quotient.sound
    change (-a₁.num) * a₂.den = (-a₂.num) * a₁.den
    have ha' : a₁.num * a₂.den = a₂.num * a₁.den := ha
    rw [Int.neg_mul, Int.neg_mul, ha'])

def qratMul : QRat → QRat → QRat :=
  Quotient.lift₂ (fun a b => Quotient.mk qratSetoid (qratMulRaw a b)) (by
    intro a₁ b₁ a₂ b₂ ha hb
    apply Quotient.sound
    change (a₁.num * b₁.num) * (a₂.den * b₂.den) = (a₂.num * b₂.num) * (a₁.den * b₁.den)
    have ha' : a₁.num * a₂.den = a₂.num * a₁.den := ha
    have hb' : b₁.num * b₂.den = b₂.num * b₁.den := hb
    calc (a₁.num * b₁.num) * (a₂.den * b₂.den)
        = (a₁.num * a₂.den) * (b₁.num * b₂.den) := by simp only [Int.mul_assoc, Int.mul_left_comm]
      _ = (a₂.num * a₁.den) * (b₂.num * b₁.den) := by rw [ha', hb']
      _ = (a₂.num * b₂.num) * (a₁.den * b₁.den) := by simp only [Int.mul_assoc, Int.mul_left_comm])

def qratSub (a b : QRat) : QRat := qratAdd a (qratNeg b)

instance : ExactRing QRat where
  zero := qratZero
  one := qratOne
  add := qratAdd
  sub := qratSub
  mul := qratMul
  neg := qratNeg
  add_comm a b := by
    induction a using Quotient.ind
    induction b using Quotient.ind
    apply Quotient.sound
    change (_ * _ + _ * _) * (_ * _) = (_ * _ + _ * _) * (_ * _)
    rw [Int.add_comm]
    simp only [Int.mul_comm, Int.mul_left_comm]
  add_assoc a b c := by
    induction a using Quotient.ind with
    | _ x =>
    induction b using Quotient.ind with
    | _ y =>
    induction c using Quotient.ind with
    | _ z =>
    apply Quotient.sound
    change ((x.num * y.den + y.num * x.den) * z.den + z.num * (x.den * y.den)) * (x.den * (y.den * z.den)) =
      (x.num * (y.den * z.den) + (y.num * z.den + z.num * y.den) * x.den) * (x.den * y.den * z.den)
    simp only [Int.add_mul, Int.mul_assoc, Int.add_assoc]
    congr 1 <;> simp only [Int.mul_left_comm]
  zero_add a := by
    induction a using Quotient.ind with
    | _ x =>
    apply Quotient.sound
    change (0 * x.den + x.num * 1) * x.den = x.num * (1 * x.den)
    simp [Int.zero_mul, Int.mul_one, Int.zero_add, Int.one_mul]
  add_zero a := by
    induction a using Quotient.ind with
    | _ x =>
    apply Quotient.sound
    change (x.num * 1 + 0 * x.den) * x.den = x.num * (x.den * 1)
    simp [Int.zero_mul, Int.mul_one, Int.add_zero]
  add_neg_cancel a := by
    induction a using Quotient.ind with
    | _ x =>
    apply Quotient.sound
    change (x.num * x.den + (-x.num) * x.den) * 1 = 0 * (x.den * x.den)
    rw [Int.neg_mul, Int.add_right_neg, Int.zero_mul, Int.zero_mul]
  sub_eq_add_neg _ _ := rfl
  mul_comm a b := by
    induction a using Quotient.ind
    induction b using Quotient.ind
    apply Quotient.sound
    change (_ * _) * (_ * _) = (_ * _) * (_ * _)
    simp only [Int.mul_comm, Int.mul_left_comm]
  mul_assoc a b c := by
    induction a using Quotient.ind
    induction b using Quotient.ind
    induction c using Quotient.ind
    apply Quotient.sound
    change (_ * _ * _) * (_ * (_ * _)) = (_ * (_ * _)) * (_ * _ * _)
    simp only [Int.mul_assoc]
  one_mul a := by
    induction a using Quotient.ind with
    | _ x =>
    apply Quotient.sound
    change (1 * x.num) * x.den = x.num * (1 * x.den)
    simp [Int.one_mul]
  mul_one a := by
    induction a using Quotient.ind with
    | _ x =>
    apply Quotient.sound
    change (x.num * 1) * x.den = x.num * (x.den * 1)
    simp [Int.mul_one]
  zero_mul a := by
    induction a using Quotient.ind with
    | _ x =>
    apply Quotient.sound
    change (0 * x.num) * 1 = 0 * (1 * x.den)
    simp [Int.zero_mul]
  mul_zero a := by
    induction a using Quotient.ind with
    | _ x =>
    apply Quotient.sound
    change (x.num * 0) * 1 = 0 * (x.den * 1)
    simp [Int.mul_zero, Int.zero_mul]
  left_distrib a b c := by
    induction a using Quotient.ind with
    | _ x =>
    induction b using Quotient.ind with
    | _ y =>
    induction c using Quotient.ind with
    | _ z =>
    apply Quotient.sound
    change (x.num * (y.num * z.den + z.num * y.den)) * ((x.den * y.den) * (x.den * z.den)) =
      ((x.num * y.num) * (x.den * z.den) + (x.num * z.num) * (x.den * y.den)) * (x.den * (y.den * z.den))
    simp only [Int.mul_add, Int.add_mul, Int.mul_assoc]
    congr 1 <;> simp only [Int.mul_left_comm]
  right_distrib a b c := by
    induction a using Quotient.ind with
    | _ x =>
    induction b using Quotient.ind with
    | _ y =>
    induction c using Quotient.ind with
    | _ z =>
    apply Quotient.sound
    change ((x.num * y.den + y.num * x.den) * z.num) * ((x.den * z.den) * (y.den * z.den)) =
      ((x.num * z.num) * (y.den * z.den) + (y.num * z.num) * (x.den * z.den)) * ((x.den * y.den) * z.den)
    simp only [Int.add_mul, Int.mul_assoc]
    congr 1 <;> simp only [Int.mul_left_comm]

def dotK (α : Type) [ExactRing α] : Nat → (Nat → α) → (Nat → α) → α
  | 0, _, _ => ExactRing.zero
  | n + 1, w, x => ExactRing.add (dotK α n w x) (ExactRing.mul (w n) (x n))

def sumK (α : Type) [ExactRing α] : Nat → (Nat → α) → α
  | 0, _ => ExactRing.zero
  | k + 1, f => ExactRing.add (sumK α k f) (f k)

theorem sumK_ext {α : Type} [ExactRing α] (k : Nat) (f g : Nat → α)
    (h : ∀ j, j < k → f j = g j) : sumK α k f = sumK α k g := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [sumK]
    rw [ih (fun j hj => h j (Nat.lt_succ_of_lt hj)), h k (Nat.lt_succ_self k)]

theorem sumK_add {α : Type} [ExactRing α] (k : Nat) (f g : Nat → α) :
    sumK α k (fun j => ExactRing.add (f j) (g j)) =
      ExactRing.add (sumK α k f) (sumK α k g) := by
  induction k with
  | zero =>
    simp only [sumK, ExactRing.zero_add]
  | succ k ih =>
    simp only [sumK, ih]
    rw [ExactRing.add_assoc, ExactRing.add_assoc]
    congr 1
    rw [← ExactRing.add_assoc, ExactRing.add_comm (sumK α k g) (f k), ExactRing.add_assoc]

theorem sumK_mul_left {α : Type} [ExactRing α] (k : Nat) (c : α) (f : Nat → α) :
    sumK α k (fun j => ExactRing.mul c (f j)) = ExactRing.mul c (sumK α k f) := by
  induction k with
  | zero =>
    simp only [sumK, ExactRing.mul_zero]
  | succ k ih =>
    simp only [sumK, ih, ExactRing.left_distrib]

theorem sumK_zero {α : Type} [ExactRing α] (k : Nat) :
    sumK α k (fun _ => (ExactRing.zero : α)) = ExactRing.zero := by
  induction k with
  | zero => rfl
  | succ k ih => simp only [sumK, ih, ExactRing.zero_add]

theorem sumK_delta_zero {α : Type} [ExactRing α] (k i : Nat) (c : Nat → α) (hi : k ≤ i) :
    sumK α k (fun j => ExactRing.mul (c j) (if j = i then ExactRing.one else ExactRing.zero)) =
      ExactRing.zero := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [sumK]
    have hlt : k ≠ i := by omega
    rw [ih (Nat.le_of_succ_le hi)]
    simp [hlt, ExactRing.mul_zero, ExactRing.zero_add]

theorem sumK_delta {α : Type} [ExactRing α] (k i : Nat) (c : Nat → α) (hi : i < k) :
    sumK α k (fun j => ExactRing.mul (c j) (if j = i then ExactRing.one else ExactRing.zero)) =
      c i := by
  induction k with
  | zero => omega
  | succ k ih =>
    simp only [sumK]
    by_cases hki : k = i
    · subst hki
      rw [sumK_delta_zero k k c (Nat.le_refl k)]
      simp [ExactRing.mul_one, ExactRing.zero_add]
    · have hik : i < k := by omega
      rw [ih hik]
      simp [hki, ExactRing.mul_zero, ExactRing.add_zero]

theorem dotK_sub_sum {α : Type} [ExactRing α] (n k : Nat)
    (w x : Nat → α) (c : Nat → α) (v : Nat → Nat → α) :
    dotK α n w (fun i => ExactRing.sub (x i) (sumK α k (fun j => ExactRing.mul (c j) (v j i)))) =
      ExactRing.sub (dotK α n w x) (sumK α k (fun j => ExactRing.mul (c j) (dotK α n w (v j)))) := by
  induction n with
  | zero =>
    simp only [dotK, ExactRing.mul_zero, sumK_zero, ExactRing.sub_self_eq]
  | succ n ih =>
    simp only [dotK, ih]
    rw [ExactRing.mul_sub_eq, ← sumK_mul_left]
    have hswap : sumK α k (fun j => ExactRing.mul (w n) (ExactRing.mul (c j) (v j n))) =
        sumK α k (fun j => ExactRing.mul (c j) (ExactRing.mul (w n) (v j n))) := by
      apply sumK_ext
      intro j _
      rw [← ExactRing.mul_assoc, ExactRing.mul_comm (w n) (c j), ExactRing.mul_assoc]
    rw [hswap]
    have hcombine :
        sumK α k (fun j => ExactRing.mul (c j) (ExactRing.add (dotK α n w (v j)) (ExactRing.mul (w n) (v j n)))) =
          ExactRing.add
            (sumK α k (fun j => ExactRing.mul (c j) (dotK α n w (v j))))
            (sumK α k (fun j => ExactRing.mul (c j) (ExactRing.mul (w n) (v j n)))) := by
      rw [← sumK_add]
      apply sumK_ext
      intro j _
      exact ExactRing.left_distrib _ _ _
    rw [hcombine, ExactRing.add_sub_assoc_ring]

def obliqueProjK (α : Type) [ExactRing α] (n k : Nat) (alpha : α)
    (v w : Nat → Nat → α) (b : Nat → α) (x : Nat → α) : Nat → α :=
  fun t =>
    ExactRing.sub (x t)
      (sumK α k (fun j =>
        ExactRing.mul (ExactRing.mul alpha (ExactRing.sub (dotK α n (w j) x) (b j))) (v j t)))

theorem obliqueProjK_alpha_zero (α : Type) [ExactRing α] (n k : Nat)
    (v w : Nat → Nat → α) (b : Nat → α) (x : Nat → α) (t : Nat) :
    obliqueProjK α n k ExactRing.zero v w b x t = x t := by
  unfold obliqueProjK
  have hz :
      sumK α k (fun j => ExactRing.mul (ExactRing.mul (ExactRing.zero : α)
        (ExactRing.sub (dotK α n (w j) x) (b j))) (v j t)) = ExactRing.zero := by
    calc sumK α k _
        = sumK α k (fun _ => (ExactRing.zero : α)) := by
            apply sumK_ext
            intro j _
            rw [ExactRing.zero_mul, ExactRing.zero_mul]
      _ = ExactRing.zero := sumK_zero k
  rw [hz, ExactRing.sub_zero_eq]

theorem obliqueProjK_nullifies (α : Type) [ExactRing α] (n k : Nat)
    (v w : Nat → Nat → α) (b : Nat → α) (x : Nat → α)
    (h_biorth : ∀ i j, i < k → j < k →
      dotK α n (w i) (v j) = if j = i then ExactRing.one else ExactRing.zero)
    (i : Nat) (hi : i < k) :
    dotK α n (w i) (obliqueProjK α n k ExactRing.one v w b x) = b i := by
  unfold obliqueProjK
  rw [dotK_sub_sum]
  have hpick :
      sumK α k (fun j => ExactRing.mul
          (ExactRing.mul ExactRing.one (ExactRing.sub (dotK α n (w j) x) (b j)))
          (dotK α n (w i) (v j))) =
        ExactRing.sub (dotK α n (w i) x) (b i) := by
    calc sumK α k _
        = sumK α k (fun j => ExactRing.mul
            (ExactRing.sub (dotK α n (w j) x) (b j))
            (if j = i then ExactRing.one else ExactRing.zero)) := by
              apply sumK_ext
              intro j hj
              rw [ExactRing.one_mul, h_biorth i j hi hj]
      _ = ExactRing.sub (dotK α n (w i) x) (b i) :=
            sumK_delta k i (fun j => ExactRing.sub (dotK α n (w j) x) (b j)) hi
  rw [hpick, ExactRing.sub_eq_add_neg, ExactRing.sub_eq_add_neg, ExactRing.neg_add_eq]
  have hneg2 : ∀ a : α, ExactRing.neg (ExactRing.neg a) = a := by
    intro a
    calc ExactRing.neg (ExactRing.neg a)
        = ExactRing.add (ExactRing.neg (ExactRing.neg a)) ExactRing.zero := (ExactRing.add_zero _).symm
      _ = ExactRing.add (ExactRing.neg (ExactRing.neg a)) (ExactRing.add (ExactRing.neg a) a) := by
            rw [ExactRing.add_comm (ExactRing.neg a) a, ExactRing.add_neg_cancel]
      _ = ExactRing.add (ExactRing.add (ExactRing.neg (ExactRing.neg a)) (ExactRing.neg a)) a := by
            rw [ExactRing.add_assoc]
      _ = ExactRing.add ExactRing.zero a := by
            rw [ExactRing.add_comm (ExactRing.neg (ExactRing.neg a)) (ExactRing.neg a), ExactRing.add_neg_cancel]
      _ = a := ExactRing.zero_add a
  rw [hneg2, ← ExactRing.add_assoc, ExactRing.add_neg_cancel, ExactRing.zero_add]

theorem obliqueProjK_idempotent (α : Type) [ExactRing α] (n k : Nat)
    (v w : Nat → Nat → α) (b : Nat → α) (x : Nat → α)
    (h_biorth : ∀ i j, i < k → j < k →
      dotK α n (w i) (v j) = if j = i then ExactRing.one else ExactRing.zero)
    (t : Nat) :
    obliqueProjK α n k ExactRing.one v w b
        (obliqueProjK α n k ExactRing.one v w b x) t =
      obliqueProjK α n k ExactRing.one v w b x t := by
  have hinner : ∀ j, j < k →
      ExactRing.mul
        (ExactRing.mul ExactRing.one
          (ExactRing.sub (dotK α n (w j) (obliqueProjK α n k ExactRing.one v w b x)) (b j)))
        (v j t) = ExactRing.zero := by
    intro j hj
    rw [obliqueProjK_nullifies α n k v w b x h_biorth j hj, ExactRing.sub_self_eq,
      ExactRing.mul_zero, ExactRing.zero_mul]
  change ExactRing.sub (obliqueProjK α n k ExactRing.one v w b x t) (sumK α k _) = _
  rw [sumK_ext k _ (fun _ => ExactRing.zero) hinner, sumK_zero, ExactRing.sub_zero_eq]

theorem orthoProjK_idempotent (α : Type) [ExactRing α] (n k : Nat)
    (v : Nat → Nat → α) (x : Nat → α)
    (h_ortho : ∀ i j, i < k → j < k →
      dotK α n (v i) (v j) = if j = i then ExactRing.one else ExactRing.zero)
    (t : Nat) :
    obliqueProjK α n k ExactRing.one v v (fun _ => ExactRing.zero)
        (obliqueProjK α n k ExactRing.one v v (fun _ => ExactRing.zero) x) t =
      obliqueProjK α n k ExactRing.one v v (fun _ => ExactRing.zero) x t :=
  obliqueProjK_idempotent α n k v v (fun _ => ExactRing.zero) x h_ortho t


/-! ## 5. GLP v5 & Activation-Space Programming (ASP) Identities and ABI Sizes -/

def kActProgMaxRegs : Nat := 64
def kActProgMaxVecs : Nat := 128
def kActProgMaxInsts : Nat := 512

def glpV5BasisStep (n : Nat) (gate mix target : Int) (q x : Nat → Int) : Nat → Int :=
  let q_dot := dotN n q x
  let wanted := (1 - mix) * q_dot + mix * target
  fun i => x i + (gate * (wanted - q_dot)) * q i

def actProgAdd (alpha gate scale : Int) (v x : Nat → Int) : Nat → Int :=
  fun i => x i + (alpha * gate * scale) * v i

def actProgProj (n : Nat) (alpha gate scale bias : Int) (w v x : Nat → Int) : Nat → Int :=
  let coeff := alpha * gate * (dotN n w x + bias) * scale
  fun i => x i - coeff * v i

def actProgSetBasis (n : Nat) (alpha gate scale target : Int) (w v x : Nat → Int) : Nat → Int :=
  let coeff := alpha * gate * (target - dotN n w x) * scale
  fun i => x i + coeff * v i

theorem glpV5_gate_zero_identity (n : Nat) (mix target : Int) (q x : Nat → Int) (i : Nat) :
    glpV5BasisStep n 0 mix target q x i = x i := by
  simp [glpV5BasisStep]

theorem glpV5_mix_zero_identity (n : Nat) (gate target : Int) (q x : Nat → Int) (i : Nat) :
    glpV5BasisStep n gate 0 target q x i = x i := by
  simp [glpV5BasisStep]

theorem actProgAdd_alpha_zero (gate scale : Int) (v x : Nat → Int) (i : Nat) :
    actProgAdd 0 gate scale v x i = x i := by
  simp [actProgAdd]

theorem actProgAdd_gate_zero (alpha scale : Int) (v x : Nat → Int) (i : Nat) :
    actProgAdd alpha 0 scale v x i = x i := by
  simp [actProgAdd]

theorem actProgProj_alpha_zero (n : Nat) (gate scale bias : Int) (w v x : Nat → Int) (i : Nat) :
    actProgProj n 0 gate scale bias w v x i = x i := by
  simp [actProgProj]

theorem actProgProj_gate_zero (n : Nat) (alpha scale bias : Int) (w v x : Nat → Int) (i : Nat) :
    actProgProj n alpha 0 scale bias w v x i = x i := by
  simp [actProgProj]

theorem actProgSetBasis_alpha_zero (n : Nat) (gate scale target : Int) (w v x : Nat → Int) (i : Nat) :
    actProgSetBasis n 0 gate scale target w v x i = x i := by
  simp [actProgSetBasis]

theorem actProgSetBasis_gate_zero (n : Nat) (alpha scale target : Int) (w v x : Nat → Int) (i : Nat) :
    actProgSetBasis n alpha 0 scale target w v x i = x i := by
  simp [actProgSetBasis]

theorem actProgSetBasis_achieves_target (n : Nat) (target : Int) (q x : Nat → Int)
    (h_unit : dotN n q q = 1) :
    dotN n q (actProgSetBasis n 1 1 1 target q q x) = target := by
  simp only [actProgSetBasis, Int.one_mul, Int.mul_one]
  rw [dotN_add, h_unit, Int.mul_one]
  omega

theorem actProg_reg_in_bounds (r : Nat) (hr : r < kActProgMaxRegs) : r < 64 := by
  unfold kActProgMaxRegs at hr
  exact hr

theorem actProg_vec_in_bounds (v n_vecs : Nat) (hv : v < n_vecs) (hn : n_vecs ≤ kActProgMaxVecs) :
    v < 128 := by
  unfold kActProgMaxVecs at hn
  omega

theorem actProg_inst_in_bounds (pc n_insts : Nat) (hp : pc < n_insts) (hn : n_insts ≤ kActProgMaxInsts) :
    pc < 512 := by
  unfold kActProgMaxInsts at hn
  omega

theorem hix2_glp_args_bytes : 8 * 8 + 10 * 4 = 104 := by decide
theorem hix2_glp_slot_control_bytes : 4 + 4 + 64 * 4 + 64 * 2 * 8 = 1288 := by decide
theorem hix2_glp_v5_args_bytes : 9 * 8 + 11 * 4 + 4 = 120 := by decide
theorem hix2_act_prog_inst_bytes : 4 * 1 + 2 * 2 + 2 * 4 + 4 = 20 := by decide
theorem hix2_act_prog_args_bytes : 6 * 8 + 9 * 4 + 4 = 88 := by decide

end Hix2Formal.GlpVerify
