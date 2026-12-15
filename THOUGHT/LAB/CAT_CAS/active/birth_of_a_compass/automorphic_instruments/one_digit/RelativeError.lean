/- Two conditional decompositions of common log error.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify252.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer relative orientation to other split primes from odd magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
LEAN_OVERRIDE: user_requested
-/

import Std
set_option autoImplicit false
namespace RelativeError
open Std Lean.Grind
variable {R : Type} [CommRing R]

theorem variation (x y f g : R) :
    (x+y)*(f+g)-x*f = x*g+f*y+y*g := by
-- BEGIN_PROOF:variation
  grind
-- END_PROOF:variation

theorem residual (q s t u x z : R) (gap : z*z = 2*(q+t)-(s+u)^2) :
    2*x*(z-x)-2*(t-s*u) = (2*q-s*s-x*x)-u*u-(z-x)^2 := by
-- BEGIN_PROOF:residual
  grind
-- END_PROOF:residual

theorem secant (q s t u x z : R) (gap : z*z = 2*(q+t)-(s+u)^2) :
    (z+x)*(z-x) = 2*(t-s*u)+(2*q-s*s-x*x)-u*u := by
-- BEGIN_PROOF:secant
  grind
-- END_PROOF:secant

theorem common (x y a b e : R) : (x*a+y*b)*e = x*(e*a)+y*(e*b) := by
-- BEGIN_PROOF:common
  grind
-- END_PROOF:common

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

-- An error vector in one input cube also lies in every larger cube.
theorem nested (x e h : R) (small : -e <= x ∧ x <= e) (wide : e <= h) :
    -h <= x ∧ x <= h := by
-- BEGIN_PROOF:nested
  grind
-- END_PROOF:nested

end RelativeError
#print axioms RelativeError.variation
#print axioms RelativeError.residual
#print axioms RelativeError.secant
#print axioms RelativeError.common
#print axioms RelativeError.nested
