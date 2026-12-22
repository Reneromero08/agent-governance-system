/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer an erased Euler polynomial and global scale from critical line directions
OFF-FRAME: scalar real reflection, integer scale ceiling, one prime erasure, stable real polynomial grammar
-/
import Std
set_option autoImplicit false
namespace Alias
open Lean.Grind
variable {K : Type} [Field K]

theorem swap (x y e : K) (h : x*y = 1) (s : e^2 = 1) :
    e*(1+e*x) = x*(1+e*y) := by
-- BEGIN_PROOF:swap
  grind
-- END_PROOF:swap

theorem recover (a b c d x y u v : K)
    (f : a*x+b*y = u) (g : c*x+d*y = v) :
    (a*d-b*c)*x = d*u-b*v := by
-- BEGIN_PROOF:recover
  rw [← f, ← g]
  grind
-- END_PROOF:recover

theorem direction (a b r s t : K) (h : a*s = b*r) :
    (t*a)*s = (t*b)*r := by
-- BEGIN_PROOF:direction
  have p := congrArg (fun z : K => t*z) h
  grind
-- END_PROOF:direction
end Alias
#print axioms Alias.swap
#print axioms Alias.recover
#print axioms Alias.direction
