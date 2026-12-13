/-
If even the closest value to zero is infeasible, reject the entire error interval.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B bound_audit.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose one decimal before observing its value
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false

namespace Margin

theorem reject (p k x y e d : Rat) (hp : 0 ≤ p) (hd : 0 ≤ d)
    (side : d ≤ y-e ∨ d ≤ -y-e) (failure : k < p*(d*d))
    (feasible : p*(x*x) ≤ k) : ¬ (-e ≤ x-y ∧ x-y ≤ e) := by
-- BEGIN_PROOF:reject
  intro near
  have monotone (u : Rat) (hu : d ≤ u) : d*d ≤ u*u := by
    have a := Rat.mul_le_mul_of_nonneg_left hu hd
    have b := Rat.mul_le_mul_of_nonneg_right hu (show 0 ≤ u by grind)
    grind
  have square : d*d ≤ x*x := by
    rcases side with plus | minus
    · have z : d ≤ x := by grind
      exact monotone x z
    · have z : d ≤ -x := by grind
      have m := monotone (-x) z
      grind
  have c := Rat.mul_le_mul_of_nonneg_left square hp
  grind
-- END_PROOF:reject

end Margin
#print axioms Margin.reject
