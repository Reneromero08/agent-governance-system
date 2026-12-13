/-
Error identities for estimating one or two missing prime weights from spacing differences.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B certify200.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false

namespace Contrast

/-- A common contribution to two local fits cancels. -/
theorem difference (w u v a b c d e f : Rat)
    (x : Rat) (y : Rat)
    (first : x = w+a*u+b*v+e) (second : y = w+c*u+d*v+f) :
    x-y = (a-c)*u+(b-d)*v+(e-f) := by
-- BEGIN_PROOF:difference
  rw [first, second]
  grind
-- END_PROOF:difference

/-- Error of a one-coordinate readout, including leakage from the other prime. -/
theorem single (c d u v y f s : Rat)
    (obs : y = c*u+d*v+f) (fit : c*s = y) :
    c*(s-u) = d*v+f := by
-- BEGIN_PROOF:single
  grind
-- END_PROOF:single

/-- Residuals in the two differences are amplified by the inverse determinant. -/
theorem solve (a b c d u v x y e f s t : Rat)
    (first : x = a*u+b*v+e) (second : y = c*u+d*v+f)
    (fit1 : (a*d-b*c)*s = d*x-b*y)
    (fit2 : (a*d-b*c)*t = a*y-c*x) :
    (a*d-b*c)*(s-u) = d*e-b*f ∧ (a*d-b*c)*(t-v) = a*f-c*e := by
-- BEGIN_PROOF:solve
  rw [first, second] at fit1 fit2
  constructor <;> grind
-- END_PROOF:solve

/-- Moving only the .035 observation leaves the .040 minus .025 estimate
unchanged. The second recovered weight can still move. -/
theorem shift (a b c d x y delta t t' : Rat)
    (fit : (a*d-b*c)*t = a*y-c*x)
    (moved : (a*d-b*c)*t' = a*y-c*(x+delta)) :
    (a*d-b*c)*(t'-t) = -c*delta := by
-- BEGIN_PROOF:shift
  grind
-- END_PROOF:shift

end Contrast
#print axioms Contrast.difference
#print axioms Contrast.single
#print axioms Contrast.solve
#print axioms Contrast.shift
