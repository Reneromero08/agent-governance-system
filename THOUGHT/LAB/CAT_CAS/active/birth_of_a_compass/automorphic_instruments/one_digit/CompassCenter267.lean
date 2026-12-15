/- Check the point reader's product, convexity and rounding rules.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify267.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
LEAN_OVERRIDE: user_requested
-/

import Std
set_option autoImplicit false
namespace CompassCenter267
open Std Lean.Grind
variable {R : Type} [CommRing R]

theorem residual (u v p q : R) :
    u*v - (u-p)*(v-q) = u*q + v*p - p*q := by
-- BEGIN_PROOF:residual
  grind
-- END_PROOF:residual

theorem center (x y c d a : R) :
    a*x + (1-a)*y - (a*c + (1-a)*d) =
      a*(x-c) + (1-a)*(y-d) := by
-- BEGIN_PROOF:center
  grind
-- END_PROOF:center

theorem square (x y a : R) :
    a*x^2 + (1-a)*y^2 - (a*x+(1-a)*y)^2 = a*(1-a)*(x-y)^2 := by
-- BEGIN_PROOF:square
  grind
-- END_PROOF:square

theorem combine (primary rest radius : Nat) (eq : radius = primary+rest)
    (x a b : Nat) (tri : x ≤ a+b) (h : a ≤ primary) (k : b ≤ rest) :
    x ≤ radius := by
-- BEGIN_PROOF:combine
  omega
-- END_PROOF:combine

theorem deliver (x radius point : Nat) (h : x ≤ radius)
    (eq : point = radius+2) (actual : Nat) (r : actual ≤ x+2) :
    actual ≤ point := by
-- BEGIN_PROOF:deliver
  omega
-- END_PROOF:deliver

theorem enclose (a b c : Nat) (total : 4 ≤ a+b+c) :
    2 ≤ a ∨ 2 ≤ b ∨ 2 ≤ c := by
-- BEGIN_PROOF:enclose
  omega
-- END_PROOF:enclose

end CompassCenter267
#print axioms CompassCenter267.residual
#print axioms CompassCenter267.center
#print axioms CompassCenter267.square
#print axioms CompassCenter267.combine
#print axioms CompassCenter267.deliver
#print axioms CompassCenter267.enclose
