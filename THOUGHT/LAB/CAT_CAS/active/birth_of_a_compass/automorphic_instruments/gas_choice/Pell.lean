/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: decide an unknown modular weight with finite precision in the complex gas and on its reflection line
OFF-FRAME: known center coordinates, level one spaces, bounded absolute error, arbitrary complex mixtures
-/
import Std
set_option autoImplicit false
namespace Pell
open Lean.Grind
variable {K : Type} [Field K]

theorem cubic (x t : K) :
    ((x-1)*x-t*t)*(x+1) - ((x-1)*t + t*x)*t = x*(x^2-3*t^2-1) := by
-- BEGIN_PROOF:cubic
  grind
-- END_PROOF:cubic

theorem recur (x t : K) (h : x^2-3*t^2 = 1) :
    (7*x+12*t)^2-3*(4*x+7*t)^2 = 1 := by
-- BEGIN_PROOF:recur
  grind
-- END_PROOF:recur

theorem tie (i : K) (h : i^2 = -1) :
    (6+4*i)*(7+4*i)*(8+4*i) = 520*i := by
-- BEGIN_PROOF:tie
  grind
-- END_PROOF:tie

end Pell
#print axioms Pell.cubic
#print axioms Pell.recur
#print axioms Pell.tie
