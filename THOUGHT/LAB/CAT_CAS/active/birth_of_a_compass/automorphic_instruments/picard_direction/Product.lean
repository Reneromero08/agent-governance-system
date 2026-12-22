/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: acquire masked critical directions by eliminating spatial reflection defects
OFF-FRAME: occupied Picard parents, common calibration, level one reflection, local Hecke recurrence
-/
import Std
set_option autoImplicit false
namespace Product
open Lean.Grind
variable {K : Type} [Field K]

theorem rankOne (a b d w x y z : K)
    (h0 : w = d) (h1 : x = d*b) (h2 : y = d*a) (h3 : z = d*(a*b)) :
    w*z = x*y := by
-- BEGIN_PROOF:rankOne
  rw [h0,h1,h2,h3]
  grind
-- END_PROOF:rankOne

theorem eliminate (a b r s t u v w x y : K)
    (h : r+s*b+t*a+u*(a*b) = 0) (k : v+w*b+x*a+y*(a*b) = 0) :
    (r+t*a)*(w+y*a) = (v+x*a)*(s+u*a) := by
-- BEGIN_PROOF:eliminate
  have p := congrArg (fun z : K => z*(w+y*a)) h
  have q := congrArg (fun z : K => z*(s+u*a)) k
  grind
-- END_PROOF:eliminate

theorem transport (a b c d u v w x : K)
    (h : a*b = c+d*x) :
    u - a*v*b + w = u - v*c - d*v*x + w := by
-- BEGIN_PROOF:transport
  have p := congrArg (fun z : K => z*v) h
  grind
-- END_PROOF:transport
end Product
#print axioms Product.rankOne
#print axioms Product.eliminate
#print axioms Product.transport
