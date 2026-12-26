/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: discover global lattice ambiguity hidden by every local quadratic measurement
OFF-FRAME: binary integral positive forms, unlabelled congruence counts, one minimum and binary spatial cutoffs
-/
import Std
set_option autoImplicit false
namespace Orbit
open Lean.Grind

theorem square {K : Type} [CommRing K] (a b c x y : K) :
    4*a*(a*x^2+b*x*y+c*y^2) = (2*a*x+b*y)^2+(4*a*c-b^2)*y^2 := by
-- BEGIN_PROOF:square
  grind
-- END_PROOF:square

theorem transport {K : Type} [CommRing K] (a b c d f e t x y : K)
    (sgn : e*e=1) (cross : e*(2*a*t+b)=d) (last : a*t*t+b*t+c=f) :
    a*(e*x+t*y)^2 + b*(e*x+t*y)*y + c*y^2 = a*x^2+d*x*y+f*y^2 := by
-- BEGIN_PROOF:transport
  grind
-- END_PROOF:transport

theorem sign_lock (a b d n : Int)
    (hb : 0 < b) (hd : 0 < d) (h : b < a) (k : d < a)
    (cover : d-b = 2*a*n ∨ d+b = 2*a*n) : d=b := by
-- BEGIN_PROOF:sign_lock
  have hp : 0 ≤ 2*a := by omega
  by_cases ht : n < 0
  · have hl := Int.mul_le_mul_of_nonneg_left (show n ≤ -1 by omega) hp
    omega
  by_cases ht' : n = 0
  · subst n
    omega
  have hr := Int.mul_le_mul_of_nonneg_left (show 1 ≤ n by omega) hp
  omega
-- END_PROOF:sign_lock
end Orbit
#print axioms Orbit.square
#print axioms Orbit.transport
#print axioms Orbit.sign_lock
