/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: read simultaneous good-prime losses in a noisy critical-line phase
OFF-FRAME: known gamma family, bounded conductor and erasures, unit local roots with real sum and determinant
-/
import Std
set_option autoImplicit false
namespace Harmonics
open Lean.Grind
variable {K : Type} [Field K]

theorem tracePair (x y a b t : K)
    (h : a = x+y) (g : b*t = x*x+y*y) :
    a*a-b*t = 2*x*y := by
-- BEGIN_PROOF:tracePair
  rw [h,g]
  grind
-- END_PROOF:tracePair

theorem diameter (a b c d u v n : K)
    (h : a*a-n*u = 2*c) (g : b*b-n*v = 2*d) :
    2*(c-d) = (a+b)*(a-b)-n*(u-v) := by
-- BEGIN_PROOF:diameter
  grind
-- END_PROOF:diameter

theorem zeroTrace (x y z : K)
    (h : x+y = 0) :
    (1-x*z)*(1-y*z) = 1+x*y*z*z := by
-- BEGIN_PROOF:zeroTrace
  have i := congrArg (fun a : K => a*z) h
  grind
-- END_PROOF:zeroTrace
end Harmonics
#print axioms Harmonics.tracePair
#print axioms Harmonics.diameter
#print axioms Harmonics.zeroTrace
