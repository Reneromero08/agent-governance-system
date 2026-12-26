/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the missing local response, completion and channel matching from complex gas measurements
OFF-FRAME: bounded gamma and reflection search, entire prime erasure, scalar global transport, calibrated complex values
-/
import Std
set_option autoImplicit false
namespace ShiftLaw
open Lean.Grind
variable {K : Type} [CommRing K]

theorem cancel (a b c d e f g h : K) :
    (a*e)*(b*f)*(c*g)*(d*h)=(a*f)*(b*e)*(c*h)*(d*g) := by
-- BEGIN_PROOF:cancel
  grind
-- END_PROOF:cancel

theorem harmonic (u v w : K) :
    (1-u)*(1-v)*(1-w)=1-u-v-w+u*v+u*w+v*w-u*v*w := by
-- BEGIN_PROOF:harmonic
  grind
-- END_PROOF:harmonic

theorem tilted (a b x y r s u v : K)
    (h : x*b=y*a) (k : u*s=v*r) :
    (x*u)*(b*s)=(y*v)*(a*r) := by
-- BEGIN_PROOF:tilted
  grind
-- END_PROOF:tilted
end ShiftLaw
#print axioms ShiftLaw.cancel
#print axioms ShiftLaw.harmonic
#print axioms ShiftLaw.tilted
