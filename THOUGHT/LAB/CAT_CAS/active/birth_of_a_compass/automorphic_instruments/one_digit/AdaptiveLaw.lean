/- Three unknown weights against a deterministic observer with adaptive heights.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh adaptive229.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 decide which readings identify three weights before opening the grades
BRANCH_STATUS: OPEN
OFF_MOONSHOT: angular observations of Gaussian Euler products with unknown gain
OFF-FRAME: estimates real weights from ordered log magnitudes
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace AdaptiveLaw
open Std Lean.Grind
set_option maxHeartbeats 1000000

variable {R : Type} [CommRing R]

def F (r x p : R) := (1-r*r)^2 + r*r*x*x + 4*r*r*p*p - 2*r*(1+r*r)*x*p
def N (r x p : R) := r*(1+r*r)*p-r*r*x
def K (r x p q : R) :=
  (1+r*r)*((1-r*r)^2-r*r*(x*x+4*p*q))+4*r^3*x*(p+q)

theorem derivative (r x p q : R) :
    N r x q * F r x p - N r x p * F r x q = r*(q-p)*K r x p q := by
-- BEGIN_PROOF:derivative
  unfold F N K
  grind
-- END_PROOF:derivative

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

-- Each of two free coordinates moves the second log contrast by at most w/5.
theorem reserve (a b w : R) (hw : 0 < w)
    (ha : -w ≤ 5*a ∧ 5*a ≤ w) (hb : -w ≤ 5*b ∧ 5*b ≤ w) :
    -w < 2*(a+b) ∧ 2*(a+b) < w := by
-- BEGIN_PROOF:reserve
  grind
-- END_PROOF:reserve

-- On opposite sides of the square one coordinate is +/- 1/20.
theorem apart (x est : R) (hx : 20*x = 1 ∨ 20*x = -1)
    (h : -3 ≤ 100*(est-x) ∧ 100*(est-x) ≤ 3)
    (k : -3 ≤ 100*(est+x) ∧ 100*(est+x) ≤ 3) : False := by
-- BEGIN_PROOF:apart
  grind
-- END_PROOF:apart

end AdaptiveLaw
#print axioms AdaptiveLaw.derivative
#print axioms AdaptiveLaw.reserve
#print axioms AdaptiveLaw.apart
