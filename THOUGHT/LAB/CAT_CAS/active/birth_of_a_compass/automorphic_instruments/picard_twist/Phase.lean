/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reconstruct finite arithmetic from the location of spatial reflection and a selected Euler factor
OFF-FRAME: full Gaussian parent, prime quadratic twists trivial on units, height and prime access
-/
import Std
set_option autoImplicit false
namespace Phase
open Lean.Grind
variable {K : Type} [Field K]
def re4 (x y : K) := (x*x-y*y)^2-(2*x*y)^2
def im4 (x y : K) := 2*(x*x-y*y)*(2*x*y)

theorem eight (x y : K) :
    2 * re4 x (-y) * im4 x (-y) =
      -8*x*y*(x^2-y^2)*(x^4-6*x^2*y^2+y^4) := by
-- BEGIN_PROOF:eight
  unfold re4 im4
  grind
-- END_PROOF:eight

theorem sense (a b c d : K) :
    a*(d*a-c*b) + b*(c*a+d*b) = d*(a*a+b*b) := by
-- BEGIN_PROOF:sense
  grind
-- END_PROOF:sense

theorem reflected (a b c d : K) :
    (c*a+d*b)^2 + (d*a-c*b)^2 = (c^2+d^2)*(a^2+b^2) := by
-- BEGIN_PROOF:reflected
  grind
-- END_PROOF:reflected

theorem residue (x y t : K) (h : t*t = -1) :
    (x+y*t)*(x-y*t) = x^2+y^2 := by
-- BEGIN_PROOF:residue
  grind
-- END_PROOF:residue
end Phase
#print axioms Phase.eight
#print axioms Phase.sense
#print axioms Phase.reflected
#print axioms Phase.residue
