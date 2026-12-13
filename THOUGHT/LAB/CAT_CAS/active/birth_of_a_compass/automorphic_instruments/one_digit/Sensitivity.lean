/-
Knowability of one hidden coordinate with an unrestricted common offset.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B exact204.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false

namespace Sensitivity

/-- One common offset and independent bounded remainders. -/
def fits (x y a b A B u : Rat) : Prop :=
  ∃ w : Rat, -A ≤ x-w-a*u ∧ x-w-a*u ≤ A ∧ -B ≤ y-w-b*u ∧ y-w-b*u ≤ B

/-- Eliminating the offset gives the entire feasible interval. -/
theorem eliminate (x y a b A B u : Rat) (ha : 0 ≤ A) (hb : 0 ≤ B) :
    fits x y a b A B u ↔
      -(A+B) ≤ (y-x)-(b-a)*u ∧ (y-x)-(b-a)*u ≤ A+B := by
-- BEGIN_PROOF:eliminate
  constructor
  · rintro ⟨w,h⟩
    grind
  · intro h
    by_cases hle : x-a*u-A ≤ y-b*u-B
    · exact ⟨y-b*u-B, by grind⟩
    · exact ⟨x-a*u-A, by grind⟩
-- END_PROOF:eliminate

/-- When both gains agree, one feasible value implies all are feasible. -/
theorem same (x y a A B u v : Rat) (known : fits x y a a A B u) : fits x y a a A B v := by
-- BEGIN_PROOF:same
  obtain ⟨w,h⟩ := known
  exact ⟨w+a*(u-v), by grind⟩
-- END_PROOF:same

/-- The signed error depends only on the difference of remainders. -/
theorem error (x y a b w u e f z : Rat)
    (hx : x=w+a*u+e) (hy : y=w+b*u+f) (hz : (b-a)*z=y-x) :
    (b-a)*(z-u) = f-e := by
-- BEGIN_PROOF:error
  grind
-- END_PROOF:error

/-- Both extremes are attainable. A single estimate cannot beat the radius
    on both, measuring error in units of the response difference. -/
theorem extremes (x y a b A B l h z : Rat) (ha : 0 ≤ A) (hb : 0 ≤ B)
    (left : (b-a)*l=y-x-(A+B)) (right : (b-a)*h=y-x+(A+B)) :
    fits x y a b A B l ∧ fits x y a b A B h ∧
    (A+B ≤ (b-a)*(z-l) ∨ A+B ≤ (b-a)*(h-z)) := by
-- BEGIN_PROOF:extremes
  rw [eliminate x y a b A B l ha hb, eliminate x y a b A B h ha hb]
  grind
-- END_PROOF:extremes

/-- For fixed operators let t multiply the floor variances. -/
theorem reversal (v f u g t : Rat) :
    v + t*f < u + t*g ↔ t*(f-g) < u-v := by
-- BEGIN_PROOF:reversal
  grind
-- END_PROOF:reversal

end Sensitivity
#print axioms Sensitivity.eliminate
#print axioms Sensitivity.same
#print axioms Sensitivity.error
#print axioms Sensitivity.extremes
#print axioms Sensitivity.reversal
