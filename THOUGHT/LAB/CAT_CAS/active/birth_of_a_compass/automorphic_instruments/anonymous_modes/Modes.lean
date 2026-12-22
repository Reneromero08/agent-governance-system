/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the group law from rankings and separate prediction across waves from prediction across primes
OFF-FRAME: linked anonymous rows, odd abelian family, generic real character readings, direct prime access
-/
import Std
set_option autoImplicit false
namespace ModeLaw
open Lean.Grind
variable {K : Type} [CommRing K]

theorem pivot (a b c s : K) :
    (a*c+b*s)+(a*c-b*s) = 2*a*c := by
-- BEGIN_PROOF:pivot
  grind
-- END_PROOF:pivot

theorem transport (a b c d r t : K) :
    (a*(c*r+d*t)+b*(d*r-c*t)) - (a*(c*r-d*t)+b*(d*r+c*t)) =
      2*t*(a*d-b*c) := by
-- BEGIN_PROOF:transport
  grind
-- END_PROOF:transport

theorem link (x y u v z : K) (h : z=x*u-y*v) :
    x*u-z = y*v := by
-- BEGIN_PROOF:link
  grind
-- END_PROOF:link

end ModeLaw
#print axioms ModeLaw.pivot
#print axioms ModeLaw.transport
#print axioms ModeLaw.link
