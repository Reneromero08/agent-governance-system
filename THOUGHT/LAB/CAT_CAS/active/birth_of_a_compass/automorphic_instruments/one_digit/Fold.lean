/-
Algebra for a geometric majorant and the quotient of two approximate Mellin values.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B fold196.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false

namespace Fold

/-- Sum a geometric majorant in units of the first term. -/
def tail (q : Rat) : Nat → Rat
  | 0 => 0
  | n+1 => q*(1+tail q n)

theorem charge (q c : Rat) (nonneg : 0 ≤ q) (limit : 0 ≤ c)
    (h : q*(1+c) ≤ c) (n : Nat) : tail q n ≤ c := by
-- BEGIN_PROOF:charge
  induction n with
  | zero => exact limit
  | succ n ih =>
    rw [tail]
    have := Rat.mul_le_mul_of_nonneg_left ih nonneg
    grind
-- END_PROOF:charge

/-- If the normalized numerator and denominator have errors
bounded by e, triangle inequalities give the middle hypothesis. -/
theorem ratio (e r a : Rat) (small : e < 1)
    (estimate : r*(1-e) ≤ 2*e) (budget : 2*e < a*(1-e)) : r < a := by
-- BEGIN_PROOF:ratio
  apply Classical.byContradiction
  intro bad
  have := Rat.mul_nonneg (show 0 ≤ r-a by grind) (show 0 ≤ 1-e by grind)
  grind
-- END_PROOF:ratio

end Fold
#print axioms Fold.charge
#print axioms Fold.ratio
