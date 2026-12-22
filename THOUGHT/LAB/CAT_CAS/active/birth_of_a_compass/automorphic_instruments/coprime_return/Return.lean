/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: separate repeated prime action from the prime square coefficient on signed waves
OFF-FRAME: level one holomorphic ring, even bounded weight, exact scalar observations, supplied coprime factorization for interpretation
-/
import Std
set_option autoImplicit false
namespace ReturnLaw
open Lean.Grind
variable {K : Type} [Field K]

theorem correction (a x y h : K)
    (p : h = a*x+y) :
    h = y ↔ a*x = 0 := by
-- BEGIN_PROOF:correction
  rw [p]
  grind
-- END_PROOF:correction

theorem central (z w : K) (h : z*w = 1) :
    z+w-2 = (z-1)^2*w := by
-- BEGIN_PROOF:central
  grind
-- END_PROOF:central

theorem mirror (z w a : K) :
    z^2+a*z+1 - (w^2+a*w+1) = (z-w)*(z+w+a) := by
-- BEGIN_PROOF:mirror
  grind
-- END_PROOF:mirror
end ReturnLaw
#print axioms ReturnLaw.correction
#print axioms ReturnLaw.central
#print axioms ReturnLaw.mirror
