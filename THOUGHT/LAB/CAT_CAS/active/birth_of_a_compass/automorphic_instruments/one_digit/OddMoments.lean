/- Conditional algebra for log harmonics of the odd split-prime factor.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify251.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer prime invariants from odd angular magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard calibration on the existing 76 levels
OFF-FRAME: estimate coefficients under unknown constant gain
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace OddMoments
open Std Lean.Grind
set_option maxHeartbeats 3000000
variable {R : Type} [CommRing R]

-- Clear denominators of the antisymmetric pair of local Euler factors.
theorem numerator (a b z w : R) :
    (1-a*w+w^2)*(1-b*z+z^2) - (1-a*z+z^2)*(1-b*w+w^2)
    = (a-b)*(z-w)*(1-z*w) := by
-- BEGIN_PROOF:numerator
  grind
-- END_PROOF:numerator

-- c is cos(n arg nu), and g_nu has been normalized to one.
theorem first (a b c : R) :
    2*c*((a*a-1)-(b*b-1)) = (a-b)*(2*c*(a+b)) := by
-- BEGIN_PROOF:first
  grind
-- END_PROOF:first

theorem second (a b c : R) :
    (4*c^2-1)*((a^3-2*a)-(b^3-2*b)) + ((a^2-1)*b-(b^2-1)*a)
    = (a-b)*((4*c^2-1)*(a^2+a*b+b^2-2)+(1+a*b)) := by
-- BEGIN_PROOF:second
  grind
-- END_PROOF:second

-- Multiply the quadratic logarithm coefficient by two to avoid division.
theorem connected (a b c : R) :
    2*((4*c^2-1)*(a^2+a*b+b^2-2)+(1+a*b))-(2*c*(a+b))^2
    = 2*((2*c^2-1)*(a^2+b^2-4)-1) := by
-- BEGIN_PROOF:connected
  grind
-- END_PROOF:connected

theorem discriminant (a b : R) :
    2*(a^2+b^2)-(a+b)^2 = (a-b)^2 := by
-- BEGIN_PROOF:discriminant
  grind
-- END_PROOF:discriminant

theorem gain (x y g : R) : (x+g)-(y+g) = x-y := by
-- BEGIN_PROOF:gain
  grind
-- END_PROOF:gain

theorem swap (x y : R) : (-x)^2+(-y)^2 = x^2+y^2 := by
-- BEGIN_PROOF:swap
  grind
-- END_PROOF:swap

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

theorem obstruction (a b e m : R) (gap : 2*e < a-b)
    (p : -e <= m-a ∧ m-a <= e) (q : -e <= m-b ∧ m-b <= e) : False := by
-- BEGIN_PROOF:obstruction
  grind
-- END_PROOF:obstruction

theorem bit (u r : R) (pos : 0 < u) (tag : r=u ∨ r= -u) :
    (0 < r ↔ r=u) ∧ (r < 0 ↔ r= -u) := by
-- BEGIN_PROOF:bit
  grind
-- END_PROOF:bit

end OddMoments
#print axioms OddMoments.numerator
#print axioms OddMoments.first
#print axioms OddMoments.second
#print axioms OddMoments.connected
#print axioms OddMoments.discriminant
#print axioms OddMoments.gain
#print axioms OddMoments.swap
#print axioms OddMoments.obstruction
#print axioms OddMoments.bit
