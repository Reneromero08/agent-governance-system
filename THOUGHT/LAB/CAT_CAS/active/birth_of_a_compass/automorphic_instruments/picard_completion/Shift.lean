/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the completion shift from independent gas and unfolded spatial measurements
OFF-FRAME: full Gaussian inputs, fixed pure harmonic, certified cusp windows
-/
import Std
set_option autoImplicit false
namespace Shift
open Lean.Grind
variable {K : Type} [Field K]

def re (c h r x t : K) : K := c*((x+h)^2+r^2-t^2)
def im (c h x t : K) : K := 2*c*(x+h)*t

theorem curvature (c h r x t : K) :
    re c h r x 0 - re c h r x t = c*t^2 := by
-- BEGIN_PROOF:curvature
  unfold re
  grind
-- END_PROOF:curvature

theorem common (c h x t y u : K) :
    im c h x t * ((y+h)*u) = im c h y u * ((x+h)*t) := by
-- BEGIN_PROOF:common
  unfold im
  grind
-- END_PROOF:common

theorem energy (c h r p x t : K) :
    re c h r x t - re c h p x t = c*(r^2-p^2) := by
-- BEGIN_PROOF:energy
  unfold re
  grind
-- END_PROOF:energy

theorem gauge (a b u v c : K) (ha : u = c*a) (hb : v = c*b) :
    v*a = u*b := by
-- BEGIN_PROOF:gauge
  grind
-- END_PROOF:gauge
end Shift
#print axioms Shift.curvature
#print axioms Shift.common
#print axioms Shift.energy
#print axioms Shift.gauge
