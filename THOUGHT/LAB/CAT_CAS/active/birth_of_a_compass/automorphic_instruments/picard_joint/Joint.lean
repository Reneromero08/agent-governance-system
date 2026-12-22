/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: decide joint equality of two infinite angular gases at a common complex argument
OFF-FRAME: occupied full-level Gaussian windows, normalized Hecke branches, supplied angular laws and reciprocal root bounds
-/
import Std
set_option autoImplicit false
namespace Joint
open Std Lean.Grind
variable {R : Type} [CommRing R]

theorem angular (u v a b : R) :
    (a+b*(2*u))*v = a*v+b*(u*v+v*u) := by
-- BEGIN_PROOF:angular
  grind
-- END_PROOF:angular

theorem affine (u v z a b : R) :
    (z-v)*(a+b*u) = (z-u)*(a+b*v)+(u-v)*(a+b*z) := by
-- BEGIN_PROOF:affine
  grind
-- END_PROOF:affine

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

theorem jointGap (m x : R) (h : 3980*x-3560 ≤ 100000*m)
    (k : 1535-1555*x ≤ 100000*m) : 1 < 1000*m := by
-- BEGIN_PROOF:jointGap
  grind
-- END_PROOF:jointGap
theorem chooseRow (p q x : R)
    (h : 3980*x-3560 ≤ 100000*p) (k : 1535-1555*x ≤ 100000*q) :
    (23 ≤ 25*x → 1 < 1000*p) ∧ (25*x ≤ 23 → 1 < 1000*q) := by
-- BEGIN_PROOF:chooseRow
  grind
-- END_PROOF:chooseRow
end Joint
#print axioms Joint.angular
#print axioms Joint.affine
#print axioms Joint.jointGap
#print axioms Joint.chooseRow
