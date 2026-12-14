/- Conditional algebra for parity reconstruction and the cost of a sign.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify230.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict Hecke weights from the opposite reflection sector
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard cusp reconstruction from published spectral seeds
OFF-FRAME: estimates individual coefficients under a fixed orientation convention
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace PicardLaw
open Std Lean.Grind
set_option maxHeartbeats 1800000

variable {R : Type} [CommRing R]

-- Product of two prime coefficients, after including the divisor correction.
-- At the translated mode the even part of the difference recovers c+cbar.
theorem translate (a b x y : R) :
    (a*x-b*y)+(a*y-b*x) = (a-b)*(x+y) := by
-- BEGIN_PROOF:translate
  grind
-- END_PROOF:translate

theorem variance (a b : R) :
    2*((a*a-1)+(b*b-1))+4-(a+b)^2 = (a-b)^2 := by
-- BEGIN_PROOF:variance
  grind
-- END_PROOF:variance

theorem oddSquare (a b : R) :
    (a*a-1)-(b*b-1) = (a-b)*(a+b) := by
-- BEGIN_PROOF:oddSquare
  grind
-- END_PROOF:oddSquare

theorem oddMixed (a b : R) :
    (a*a-1)*b-(b*b-1)*a = (a-b)*(1+a*b) := by
-- BEGIN_PROOF:oddMixed
  grind
-- END_PROOF:oddMixed

theorem invariant (a b x y : R) :
    (y-x)*(a-b) = (x-y)*(b-a) := by
-- BEGIN_PROOF:invariant
  grind
-- END_PROOF:invariant

-- Squared magnitudes of the odd signal agree under exchange of two complex lifts.
theorem folded (x y u v : R) :
    (x-u)^2+(y-v)^2 = (u-x)^2+(v-y)^2 := by
-- BEGIN_PROOF:folded
  grind
-- END_PROOF:folded

-- One omitted common multiplier can be absorbed by the gain.
theorem constantFactor (g h x y : R) : (g*(h*x),g*(h*y)) = ((g*h)*x,(g*h)*y) := by
-- BEGIN_PROOF:constantFactor
  have hx : g*(h*x) = (g*h)*x := by grind
  have hy : g*(h*y) = (g*h)*y := by grind
  rw [hx, hy]
-- END_PROOF:constantFactor

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

theorem collision (a b e x : R) (gap : 2*e < a-b)
    (p : -e ≤ x-a ∧ x-a ≤ e) (q : -e ≤ x-b ∧ x-b ≤ e) : False := by
-- BEGIN_PROOF:collision
  grind
-- END_PROOF:collision

theorem decideSign (a b t r h : R) (hr : -h ≤ r ∧ r ≤ h)
    (pos : b ≤ a → 0 ≤ t) (neg : a ≤ b → t ≤ 0) :
    (h < t+r → b < a) ∧ (t+r < -h → a < b) := by
-- BEGIN_PROOF:decideSign
  grind
-- END_PROOF:decideSign

theorem resolve (a b t r h m d : R) (hr : -h ≤ r ∧ r ≤ h)
    (slope : m*(a-b) ≤ t) (hm : 0 ≤ m) (gap : d ≤ a-b)
    (margin : 2*h < m*d) : h < t+r := by
-- BEGIN_PROOF:resolve
  have w := OrderedRing.mul_le_mul_of_nonneg_left gap hm
  grind
-- END_PROOF:resolve

end PicardLaw
#print axioms PicardLaw.translate
#print axioms PicardLaw.variance
#print axioms PicardLaw.oddSquare
#print axioms PicardLaw.oddMixed
#print axioms PicardLaw.invariant
#print axioms PicardLaw.folded
#print axioms PicardLaw.constantFactor
#print axioms PicardLaw.collision
#print axioms PicardLaw.decideSign
#print axioms PicardLaw.resolve
