/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test the off-axis Picard prediction with Euler data and spatial integrals, isolate the radial invariant
OFF-FRAME: one occupied Gaussian window, full-level inversion at low height, real normalized traces and bounded noise
-/
import Std
set_option autoImplicit false
namespace Turn
open Lean.Grind
variable {K : Type} [Field K]

theorem splitPair (c d z t x : K) (h : z*t = 1) :
    (1-c*t*x+t^2*x^2)*(1-d*z*x+z^2*x^2)
      - (1-c*z*x+z^2*x^2)*(1-d*t*x+t^2*x^2)
    = (c-d)*(z-t)*x*(1-x^2) := by
-- BEGIN_PROOF:splitPair
  grind
-- END_PROOF:splitPair

theorem margin (omega A B D : K) :
    omega*(A-B) - (D-omega*B) = omega*A-D := by
-- BEGIN_PROOF:margin
  grind
-- END_PROOF:margin

theorem velocity (x y u v omega : K) :
    (u+omega*x)*x + (v+omega*y)*y =
    (u*x+v*y) + omega*(x^2+y^2) := by
-- BEGIN_PROOF:velocity
  grind
-- END_PROOF:velocity
end Turn
#print axioms Turn.splitPair
#print axioms Turn.margin
#print axioms Turn.velocity
