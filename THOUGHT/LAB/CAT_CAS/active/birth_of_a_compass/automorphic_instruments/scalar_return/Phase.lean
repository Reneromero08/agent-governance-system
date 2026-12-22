/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the trace geometry from one spatial wave and actively split genuine oldforms
OFF-FRAME: normalized equal trace, bounded dimension and level, divisor law family, rational commuting involutions
-/
import Std
set_option autoImplicit false
namespace Phase
open Lean.Grind
variable {K : Type} [Field K]

theorem moment (a b z : K) :
    (z*(a+b))^2 + (z*(a-b))^2 = 2*z^2*(a^2+b^2) := by
-- BEGIN_PROOF:moment
  grind
-- END_PROOF:moment

theorem divisorStep (a b x y h j : K)
    (p : h = a*x+y) (q : j = b*x+y) :
    j-h = (b-a)*x := by
-- BEGIN_PROOF:divisorStep
  rw [p,q]
  grind
-- END_PROOF:divisorStep

theorem doubleZero (e s : K)
    (h : e = -1) (k : s = -1) :
    e*s = 1 ∧ (1+e)*(1+s) = 0 := by
-- BEGIN_PROOF:doubleZero
  rw [h,k]
  grind
-- END_PROOF:doubleZero
end Phase
#print axioms Phase.moment
#print axioms Phase.divisorStep
#print axioms Phase.doubleZero
