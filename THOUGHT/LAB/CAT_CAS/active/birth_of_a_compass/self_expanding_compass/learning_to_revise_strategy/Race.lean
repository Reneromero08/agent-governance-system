/-
FRAME: calibration
CONSTRUCTION INPUTS: two potential costs with a common past-dependent baseline
VERIFICATION INPUTS: Lean kernel on exact two-outcome identities
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, detect and repair a limitation of an inherited learning rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
-/
import Std
set_option autoImplicit false
namespace Race

def gain (old : Bool) (paid center : Int) : Int :=
  if old then 2 * (paid - center) else 2 * (center - paid)

-- Average over the next fair decision at a single shared prefix.
theorem center (a b m : Int) :
    gain true a m + gain false b m = 2 * (a - b) := by
-- BEGIN_PROOF:center
  simp only [gain, ite_true, Bool.false_eq_true, ite_false]
  omega
-- END_PROOF:center

-- The same statement can include switching fees, if charged in the estimates.
theorem switches (a b m s t : Int) :
    gain true (a+s) m + gain false (b+t) m = 2 * (a - b + s - t) := by
-- BEGIN_PROOF:switches
  rw [center]
  omega
-- END_PROOF:switches

-- A tiny complete counterexample to dropping baseline predictability.
theorem leak :
    gain true 9 9 + gain false 1 1 ≠ 2 * (9 - 1) := by
-- BEGIN_PROOF:leak
  decide
-- END_PROOF:leak

end Race
#print axioms Race.center
#print axioms Race.switches
#print axioms Race.leak
