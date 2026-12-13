/-
When a separating affine question is optimal among arbitrary binary sensors.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify196.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false

namespace Mixed

/-- Relations may have many possible targets at a single sensor value. -/
def covers {V : Type} (S : V → Rat → Prop) (e : Rat) : Prop :=
  ∃ f : V → Bool, ∃ g : Bool → Rat,
    ∀ v t, S v t → t-e ≤ g (f v) ∧ g (f v) ≤ t+e

/-- A shared reading of two reflected targets obstructs every binary code. -/
theorem necessary {V : Type} (S : V → Rat → Prop) (l u d e : Rat)
    (a b v : V) (ha : S a l) (hb : S b u)
    (high : S v (l+d)) (low : S v (u-d)) (short : d ≤ u-l)
    (code : covers S e) : d ≤ 2*e := by
-- BEGIN_PROOF:necessary
  obtain ⟨f,g,fit⟩ := code
  have le := fit a l ha
  have ri := fit b u hb
  have hi := fit v (l+d) high
  have lo := fit v (u-d) low
  have cases3 : f a = f b ∨ f a = f v ∨ f b = f v := by
    cases f a <;> cases f b <;> cases f v <;> decide
  rcases cases3 with h | h | h
  · rw [h] at le
    grind
  · rw [h] at le
    grind
  · rw [h] at ri
    grind
-- END_PROOF:necessary

theorem cancel (a x y : Rat) (p : 0 < a) (h : a*x ≤ a*y) : x ≤ y := by
-- BEGIN_PROOF:cancel
  apply Classical.byContradiction
  intro bad
  have := Rat.mul_pos p (show 0 < x-y by grind)
  grind
-- END_PROOF:cancel

/-- A dual certificate constructs one threshold. A and B need only
depend on the reading. This also handles a reduced set of sensors. -/
theorem sufficient {V : Type} (S : V → Rat → Prop) (l u d a : Rat)
    (A B : V → Rat) (pa : 0 < a) (pb : 0 < 1-a)
    (bounds : ∀ v t, S v t → l ≤ t ∧ t ≤ u)
    (h : ∀ v t, S v t → a*(t-l) ≤ A v ∧ (1-a)*(u-t) ≤ B v ∧ A v+B v ≤ d) :
    covers S (d/2) := by
-- BEGIN_PROOF:sufficient
  let f := fun v => decide (A v ≤ a*d)
  refine ⟨f, fun b => if b then l+d/2 else u-d/2, ?_⟩
  intro v t ht
  obtain ⟨left,right,sum⟩ := h v t ht
  have range := bounds v t ht
  by_cases cut : A v ≤ a*d
  · have limit := cancel a (t-l) d pa (by grind)
    simp [f,cut]
    grind
  · have limit := cancel (1-a) (u-t) d pb (by grind)
    simp [f,cut]
    grind
-- END_PROOF:sufficient

/-- Reusing the same reading at the two extreme states
forces both dual weights to be strictly positive. -/
theorem interior (w d a : Rat) (pw : 0 < w) (better : d < w)
    (left : a*w ≤ d) (right : (1-a)*w ≤ d) : 0 < a ∧ 0 < 1-a := by
-- BEGIN_PROOF:interior
  constructor
  · apply Classical.byContradiction
    intro bad
    have := Rat.mul_nonneg (show 0 ≤ -a by grind) (show 0 ≤ w by grind)
    grind
  · apply Classical.byContradiction
    intro bad
    have := Rat.mul_nonneg (show 0 ≤ a-1 by grind) (show 0 ≤ w by grind)
    grind
-- END_PROOF:interior

end Mixed
#print axioms Mixed.necessary
#print axioms Mixed.sufficient
#print axioms Mixed.interior
