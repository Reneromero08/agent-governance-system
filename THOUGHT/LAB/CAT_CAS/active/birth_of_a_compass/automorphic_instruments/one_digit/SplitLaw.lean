/- Fourier inversion for three real samples in a split prime pair.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh split228.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish equal-energy complex primes using magnitude observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: isolated two-factor model with unknown common gain
OFF-FRAME: estimates two labeled real numbers from three observations
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace SplitLaw
open Std Lean.Grind
set_option maxHeartbeats 1200000

variable {K : Type} [CommRing K]

def den (a z : K) := 1-a*z+z^2

theorem swap (a b z : K) : den a z * den b z = den b z * den a z := by
-- BEGIN_PROOF:swap
  grind
-- END_PROOF:swap

-- Scaled by 2 to stay in the ring. g is a common log gain.
theorem samples (g r u v h : K) (hs : h*h=3) :
    let x := 2*g + 2*r*u
    let y := 2*g - r*u + h*r*v
    let z := 2*g - r*u - h*r*v
    2*x-y-z = 6*r*u ∧ h*(y-z) = 6*r*v := by
-- BEGIN_PROOF:samples
  dsimp
  constructor <;> grind
-- END_PROOF:samples

theorem inverse (a b c s : K) :
    let u := c*(a+b)
    let v := s*(a-b)
    s*u + c*v = 2*c*s*a ∧ s*u - c*v = 2*c*s*b := by
-- BEGIN_PROOF:inverse
  dsimp
  constructor <;> grind
-- END_PROOF:inverse

end SplitLaw
#print axioms SplitLaw.swap
#print axioms SplitLaw.samples
#print axioms SplitLaw.inverse
