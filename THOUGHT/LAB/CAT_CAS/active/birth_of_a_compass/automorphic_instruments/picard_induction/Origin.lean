/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the prime square without a local recurrence in the spatial reconstruction
OFF-FRAME: inherited occupied Picard windows, growth, parity and full level inversion
-/
import Std
set_option autoImplicit false
namespace Origin
open Lean.Grind
variable {K : Type} [Field K]

theorem square (x y a b d : K)
    (h : a = x*x+d*d*y*y-1) (k : b = 2*x*y) :
    a+d*b = (x+d*y)*(x+d*y)-1 := by
-- BEGIN_PROOF:square
  rw [h,k]
  grind
-- END_PROOF:square

theorem gap (x y a d : K)
    (h : a = x*x+d*d*y*y-1) :
    a-(x*x-1) = (d*y)*(d*y) := by
-- BEGIN_PROOF:gap
  rw [h]
  grind
-- END_PROOF:gap

theorem dilate (p u : K) (h : p*u = 1) :
    (1-u*p = 0) ∧ (u+(1-u*p)*u = u) := by
-- BEGIN_PROOF:dilate
  have e : 1-u*p = 0 := by grind
  exact ⟨e, by rw [e]; grind⟩
-- END_PROOF:dilate
end Origin
#print axioms Origin.square
#print axioms Origin.gap
#print axioms Origin.dilate
