/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reconstruct an unknown vector reflection and test the recovered arithmetic
OFF-FRAME: integer scale window, homogeneous inversion, real orthogonal involution, optional quadratic translation prior
-/
import Std
set_option autoImplicit false
namespace Mirror
open Std Lean.Grind
variable {R : Type} [CommRing R]

def form (a b c x y : R) := a*x^2+b*x*y+c*y^2

theorem cross (a b c x y r s : R) :
    (form a b c (x+r) (y+s)-form a b c x y-form a b c r s)^2+
    (4*a*c-b^2)*(x*s-y*r)^2 = 4*form a b c x y*form a b c r s := by
-- BEGIN_PROOF:cross
  unfold form
  grind
-- END_PROOF:cross

theorem twoBranches (x y z : R) (hx : x^2 = z) (hy : y^2 = z) :
    (x-y)*(x+y) = 0 := by
-- BEGIN_PROOF:twoBranches
  grind
-- END_PROOF:twoBranches

theorem shifted (a b c r s : R) :
    form a b c (2*c*s+b*r) (-b*s-2*a*r) =
    (4*a*c-b^2)*form a b c r s := by
-- BEGIN_PROOF:shifted
  unfold form
  grind
-- END_PROOF:shifted
end Mirror
#print axioms Mirror.cross
#print axioms Mirror.twoBranches
#print axioms Mirror.shifted
