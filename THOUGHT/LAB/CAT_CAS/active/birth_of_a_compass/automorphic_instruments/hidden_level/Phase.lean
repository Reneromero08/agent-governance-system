/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: distinguish the scale of the masked gas from the level of its source
OFF-FRAME: prime conductor, good prime deletion, bounded oldspace and holomorphic completion grammar
-/
import Std
set_option autoImplicit false
namespace Phase
open Lean.Grind
variable {K : Type} [Field K]

theorem reverse (p u v x y : K) (h : p*p*x*y = 1) :
    p*p*p*p*y*y*(1+u*x+v*x*x) = v + p*p*u*y + p*p*p*p*y*y := by
-- BEGIN_PROOF:reverse
  have i := congrArg (fun z : K => z*z*v) h
  have j := congrArg (fun z : K => z*p*p*y*u) h
  grind
-- END_PROOF:reverse

theorem erase (a b u v t : K) :
    a*(u+b*t)+b*(v-a*t) = a*u+b*v := by
-- BEGIN_PROOF:erase
  grind
-- END_PROOF:erase

theorem resolve (a b c d x y u v : K)
    (h : a*u+b*v=x) (k : c*u+d*v=y) :
    (a*d-b*c)*u = d*x-b*y := by
-- BEGIN_PROOF:resolve
  rw [← h,← k]
  grind
-- END_PROOF:resolve
end Phase
#print axioms Phase.reverse
#print axioms Phase.erase
#print axioms Phase.resolve
