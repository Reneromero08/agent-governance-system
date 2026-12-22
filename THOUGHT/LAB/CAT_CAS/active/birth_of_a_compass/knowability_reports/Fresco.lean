/-
FRAME: readout
OFF-FRAME: offline choice among guarded four-bit edits on isolated NativeEigenCore instances
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error fresco_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, reuse discovered interventions to learn enough for decisions after disconnection
BRANCH_STATUS: OPEN
OFF_MOONSHOT: Gaussian contexts and simulated rounding, no trained performance claim
-/
import Std
set_option autoImplicit false

namespace Fresco

def lift (b x : Rat) := x*x+2*b*x

theorem hiddenLevel (b x : Rat) : lift b x = (b+x)*(b+x)-b*b := by
-- BEGIN_PROOF:hiddenLevel
  unfold lift
  grind
-- END_PROOF:hiddenLevel

-- A proportional null vector supplies the same level from any nonzero coordinate.
theorem uniqueLevel (b c p q : Rat) (nz : q ≠ 0)
    (first : p = 2*b*q) (second : p = 2*c*q) : b = c := by
-- BEGIN_PROOF:uniqueLevel
  have h : (b-c)*q = 0 := by grind
  have h' := (Rat.mul_eq_zero.mp h).resolve_right nz
  grind
-- END_PROOF:uniqueLevel

theorem branch (b x y : Rat) (pos : 0 < b+x) (other : 0 < b+y)
    (same : lift b x = lift b y) : x = y := by
-- BEGIN_PROOF:branch
  unfold lift at *
  have h : (x-y)*(b+x+(b+y)) = 0 := by grind
  have h' : b+x+(b+y) ≠ 0 := by grind
  have z := (Rat.mul_eq_zero.mp h).resolve_right h'
  grind
-- END_PROOF:branch

-- Dropping the positivity assumption always permits this second branch.
theorem reflection (b x : Rat) : lift b (-2*b-x) = lift b x := by
-- BEGIN_PROOF:reflection
  unfold lift
  grind
-- END_PROOF:reflection

end Fresco
#print axioms Fresco.hiddenLevel
#print axioms Fresco.uniqueLevel
#print axioms Fresco.branch
#print axioms Fresco.reflection
