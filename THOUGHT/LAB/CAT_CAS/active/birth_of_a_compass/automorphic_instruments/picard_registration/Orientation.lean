/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer reflection geometry from unpaired field values and transfer to new arithmetic
OFF-FRAME: Gaussian parent, unit-invariant quadratic twists, calibrated coordinates and spatial values
-/
import Std
set_option autoImplicit false
namespace Orientation
open Lean.Grind
variable {K : Type} [Field K]
def hand (a b c d : K) := (a*a-b*b)*d-2*a*b*c

theorem direct (a b c d u v : K) :
    hand (u*a-v*b) (u*b+v*a)
      ((u*u-v*v)*c-2*u*v*d) ((u*u-v*v)*d+2*u*v*c)
      = (u*u+v*v)^2 * hand a b c d := by
-- BEGIN_PROOF:direct
  unfold hand
  grind
-- END_PROOF:direct

theorem mirror (a b c d : K) :
    hand a (-b) c (-d) = -hand a b c d := by
-- BEGIN_PROOF:mirror
  unfold hand
  grind
-- END_PROOF:mirror

theorem obstruction (a b c d u v : K)
    (h : u*u+v*v = 1)
    (x : u*a+v*b = a) (y : v*a-u*b = b)
    (z : (u*u-v*v)*c+2*u*v*d = c)
    (w : 2*u*v*c-(u*u-v*v)*d = d) :
    2 * hand a b c d = 0 := by
-- BEGIN_PROOF:obstruction
  have t := direct a (-b) c (-d) u v
  rw [mirror, h] at t
  grind
-- END_PROOF:obstruction
end Orientation
#print axioms Orientation.direct
#print axioms Orientation.mirror
#print axioms Orientation.obstruction
