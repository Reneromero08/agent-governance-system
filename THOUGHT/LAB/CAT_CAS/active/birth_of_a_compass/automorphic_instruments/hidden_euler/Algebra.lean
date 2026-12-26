/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the multiplicative waves and predict prime actions from anonymous spatial correspondences
OFF-FRAME: full inverse-paired quadratic lattice bank, index-prime actions and an odd finite abelian model
-/
import Std
set_option autoImplicit false
namespace Orbit
open Lean.Grind

theorem trace_eq {K : Type} [CommRing K] (u v x y : K)
    (hu : u*v=1) (hx : x*y=1) (same : u+v=x+y) :
    (u-x)*(u-y)=0 := by
-- BEGIN_PROOF:trace_eq
  grind
-- END_PROOF:trace_eq

theorem one_row {K : Type} [CommRing K] (a b x y z : K)
    (ha : a*x=y+z) (hb : b*x=y+z) : (a-b)*x=0 := by
-- BEGIN_PROOF:one_row
  grind
-- END_PROOF:one_row

theorem pure {K : Type} [CommRing K] (c d a b t : K)
    (hc : c*(a-t)=0) (hd : d*(b-t)=0) : c*d*(a-b)=0 := by
-- BEGIN_PROOF:pure
  grind
-- END_PROOF:pure
end Orbit
#print axioms Orbit.trace_eq
#print axioms Orbit.one_row
#print axioms Orbit.pure
