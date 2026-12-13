/-
When is one cancellation rule sharp at both ends of the feasible interval?
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B dominance206.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace Dominance

abbrev Col := Rat × Rat
def mag (u : Rat) := max u (-u)
def rad : List Col → Rat
  | [] => 0
  | (c,_)::xs => mag c + rad xs
def cap : List Col → Rat
  | [] => 0
  | (c,g)::xs => (if c = 0 then mag g else 0) + cap xs
def bias : List Col → Rat
  | [] => 0
  | (c,g)::xs => (if c = 0 then 0 else if c > 0 then g else -g) + bias xs

/-- For a fixed t, a column is (aᵢ-t*gᵢ, gᵢ).
    The same unit-box vector must realize d and the residual e. -/
def reaches : List Col → Rat → Rat → Prop
  | [], d, e => d = 0 ∧ e = 0
  | (c,g)::xs, d, e => ∃ z : Rat, (-1 ≤ z ∧ z ≤ 1) ∧ reaches xs (d-g*z) (e-c*z)

theorem capNonneg (xs : List Col) : 0 ≤ cap xs := by
-- BEGIN_PROOF:capNonneg
  induction xs with
  | nil => simp [cap]
  | cons x xs ih =>
    obtain ⟨c,g⟩ := x
    simp only [cap, mag]
    grind
-- END_PROOF:capNonneg

theorem unit (g z : Rat) (ok : -1 ≤ z ∧ z ≤ 1) :
    -mag g ≤ g*z ∧ g*z ≤ mag g := by
-- BEGIN_PROOF:unit
  unfold mag
  by_cases hg : 0 ≤ g
  · have a := Rat.mul_le_mul_of_nonneg_left ok.1 hg
    have b := Rat.mul_le_mul_of_nonneg_left ok.2 hg
    grind
  · have hn : 0 ≤ -g := by grind
    have a := Rat.mul_le_mul_of_nonneg_left ok.1 hn
    have b := Rat.mul_le_mul_of_nonneg_left ok.2 hn
    grind
-- END_PROOF:unit

theorem realize (g v : Rat) (ok : -mag g ≤ v ∧ v ≤ mag g) :
    ∃ z : Rat, (-1 ≤ z ∧ z ≤ 1) ∧ g*z = v := by
-- BEGIN_PROOF:realize
  unfold mag at ok
  by_cases hg : g = 0
  · exact ⟨0, by grind⟩
  have eq := Rat.div_mul_cancel (a := v) hg
  let z := v / g
  have same : z*g = v := eq
  refine ⟨z, ⟨?_, ?_⟩, by grind⟩
  · apply Classical.byContradiction
    intro h
    have q : 0 < -1-z := by grind
    by_cases p : 0 < g
    · have a := Rat.mul_pos q p
      grind
    · have a := Rat.mul_pos q (show 0 < -g by grind)
      grind
  · apply Classical.byContradiction
    intro h
    have q : 0 < z-1 := by grind
    by_cases p : 0 < g
    · have a := Rat.mul_pos q p
      grind
    · have a := Rat.mul_pos q (show 0 < -g by grind)
      grind
-- END_PROOF:realize

theorem splitFree (g d k : Rat) (nonneg : 0 ≤ k) :
    (∃ z : Rat, (-1 ≤ z ∧ z ≤ 1) ∧ -k ≤ d-g*z ∧ d-g*z ≤ k) ↔
    -(mag g+k) ≤ d ∧ d ≤ mag g+k := by
-- BEGIN_PROOF:splitFree
  constructor
  · rintro ⟨z, hz, he⟩
    have h := unit g z hz
    grind
  · intro ok
    let v := min (mag g) (max (-mag g) d)
    have hm : 0 ≤ mag g := by unfold mag; grind
    obtain ⟨z, hz, eq⟩ := realize g v (by unfold v; grind)
    exact ⟨z, hz, by unfold v at eq; grind⟩
-- END_PROOF:splitFree

theorem bounded (xs : List Col) (d e : Rat) (h : reaches xs d e) : e ≤ rad xs := by
-- BEGIN_PROOF:bounded
  induction xs generalizing d e with
  | nil => simp only [reaches] at h; simp [rad, h.2]
  | cons x xs ih =>
    obtain ⟨c,g⟩ := x
    obtain ⟨z,hz,he⟩ := h
    have rc := ih _ _ he
    have a := unit c z hz
    simp only [rad]
    grind
-- END_PROOF:bounded

theorem negate (xs : List Col) (d e : Rat) (h : reaches xs d e) : reaches xs (-d) (-e) := by
-- BEGIN_PROOF:negate
  induction xs generalizing d e with
  | nil => simp only [reaches] at *; grind
  | cons x xs ih =>
    obtain ⟨c,g⟩ := x
    obtain ⟨z,hz,he⟩ := h
    refine ⟨-z, by grind, ?_⟩
    have a := ih _ _ he
    rw [show -d-g*(-z) = -(d-g*z) by grind, show -e-c*(-z) = -(e-c*z) by grind]
    exact a
-- END_PROOF:negate

theorem force (c z : Rat) (nz : c ≠ 0) (eq : c*z = mag c) :
    z = (if c > 0 then 1 else -1) := by
-- BEGIN_PROOF:force
  unfold mag at eq
  grind
-- END_PROOF:force

/-- Coordinates with nonzero residual must sit at the appropriate end
of their allowed range. The others can absorb the remaining difference. -/
theorem upper (xs : List Col) (d : Rat) :
    reaches xs d (rad xs) ↔ -cap xs ≤ d-bias xs ∧ d-bias xs ≤ cap xs := by
-- BEGIN_PROOF:upper
  induction xs generalizing d with
  | nil => simp [reaches, rad, cap, bias]; grind
  | cons x xs ih =>
    obtain ⟨c,g⟩ := x
    simp only [reaches, rad, cap, bias]
    by_cases nz : c = 0
    · subst c
      simp only [ite_true, Rat.zero_mul, show mag 0 = 0 by decide, Rat.zero_add, show rad xs - 0 = rad xs by grind, ih]
      have key := splitFree g (d-bias xs) (cap xs) (capNonneg xs)
      rw [← key]
      simp only [show ∀ z : Rat, d-g*z-bias xs = d-bias xs-g*z by intro z; grind]
    · simp only [nz, ite_false, Rat.zero_add]
      constructor
      · rintro ⟨z,hz,he⟩
        have up := bounded _ _ _ he
        have un := unit c z hz
        have eq : c*z = mag c := by grind
        have fixed := force _ _ nz eq
        rw [eq, show mag c + rad xs - mag c = rad xs by grind] at he
        have h := (ih _).mp he
        rw [fixed] at h
        by_cases p : c > 0 <;> simp [p] at h ⊢ <;> grind
      · intro h
        let z : Rat := if c > 0 then 1 else -1
        have eq : c*z = mag c := by unfold z mag; grind
        refine ⟨z, by unfold z; grind, ?_⟩
        rw [eq, show mag c + rad xs - mag c = rad xs by grind, ih]
        unfold z
        by_cases p : c > 0 <;> simp [p] at h ⊢ <;> grind
-- END_PROOF:upper

theorem lower (xs : List Col) (d : Rat) :
    reaches xs d (-rad xs) ↔ -cap xs ≤ -d-bias xs ∧ -d-bias xs ≤ cap xs := by
-- BEGIN_PROOF:lower
  rw [← upper]
  constructor
  · intro h
    simpa using negate _ _ _ h
  · intro h
    simpa using negate _ _ _ h
-- END_PROOF:lower

/-- Exact criterion that the two extremal residuals are both attainable
after observing d. Their midpoint is zero. -/
theorem both (xs : List Col) (d : Rat) :
    (reaches xs d (rad xs) ∧ reaches xs d (-rad xs)) ↔
    mag d + mag (bias xs) ≤ cap xs := by
-- BEGIN_PROOF:both
  rw [upper, lower]
  unfold mag
  grind
-- END_PROOF:both

theorem recover (x y u t a b r : Rat) (ha : x = u+a) (hb : y = u+b)
    (hr : r = a-t*(a-b)) : (x-t*(x-y))-u = r := by
-- BEGIN_PROOF:recover
  grind
-- END_PROOF:recover

theorem minimax (xs : List Col) (d : Rat) (h : mag d + mag (bias xs) ≤ cap xs)
    (shift : Rat) : ∃ e : Rat, reaches xs d e ∧ rad xs + mag shift ≤ mag (e+shift) := by
-- BEGIN_PROOF:minimax
  obtain ⟨l,r⟩ := (both xs d).mpr h
  unfold mag
  by_cases h' : shift < 0
  · exact ⟨_, r, by grind⟩
  · exact ⟨_, l, by grind⟩
-- END_PROOF:minimax

theorem oppositeBound (xs : List Col) (d e : Rat) (h : reaches xs d e) :
    mag e ≤ rad xs := by
-- BEGIN_PROOF:oppositeBound
  have pos := bounded _ _ _ h
  have neg := bounded _ _ _ (negate _ _ _ h)
  unfold mag
  grind
-- END_PROOF:oppositeBound

/-- Affine identity for two nested scalar updates sharing one innovation.
    This is conditional algebra. No claim about the computed matrices. -/
theorem blend (old full inc w a b y h : Rat)
    (combine : full = w*old+(1-w)*inc) (cancel : a = y-h*inc) (promote : b = y-h*full) :
    b-a = h*w*(inc-old) := by
-- BEGIN_PROOF:blend
  grind
-- END_PROOF:blend

end Dominance
#print axioms Dominance.capNonneg
#print axioms Dominance.unit
#print axioms Dominance.realize
#print axioms Dominance.splitFree
#print axioms Dominance.bounded
#print axioms Dominance.negate
#print axioms Dominance.force
#print axioms Dominance.upper
#print axioms Dominance.lower
#print axioms Dominance.both
#print axioms Dominance.recover
#print axioms Dominance.minimax
#print axioms Dominance.oppositeBound
#print axioms Dominance.blend
