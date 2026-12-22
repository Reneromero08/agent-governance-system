/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibrate an angular channel on an independent spectrum without counting its components
OFF-FRAME: full Gaussian arithmetic, normalized positive mixtures and shared harmonic access
-/
import Std
set_option autoImplicit false
namespace Clock
open Lean.Grind
variable {K : Type} [Field K]
def area (a b c d : K) := a*d-b*c

theorem step (x y a b t : K) :
    area a b (t*a-x) (t*b-y) = area x y a b := by
-- BEGIN_PROOF:step
  unfold area
  grind
-- END_PROOF:step

theorem endpoint (x y a b t : K) :
    area x y (t*a-x) (t*b-y) + area x y a b = (t+1)*area x y a b := by
-- BEGIN_PROOF:endpoint
  unfold area
  grind
-- END_PROOF:endpoint

theorem triple (a b c s : K) (unit : c*c+s*s=1) :
    (a+b)*(c^3-3*c*s*s) = (4*c^2-3)*((a+b)*c) ∧
    (a-b)*(3*c*c*s-s^3) = (4*c^2-1)*((a-b)*s) := by
-- BEGIN_PROOF:triple
  constructor <;> grind
-- END_PROOF:triple
end Clock
#print axioms Clock.step
#print axioms Clock.endpoint
#print axioms Clock.triple
