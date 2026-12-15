/- Price the midpoint and the pair on the same circle.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh center261.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
LEAN_OVERRIDE: user_requested
-/

import Std
set_option autoImplicit false
namespace CompassCenter
open Std Lean.Grind
variable {R : Type} [CommRing R]

theorem residue (v w a b : R) : a*w-b*v+v*b=w*a := by
-- BEGIN_PROOF:residue
  grind
-- END_PROOF:residue

theorem odd (x y : R) : (x-y)*(x+y)=x^2-y^2 := by
-- BEGIN_PROOF:odd
  grind
-- END_PROOF:odd

section order
variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

theorem shift (d h e : R) (hd : 17*d=100*h)
    (he : h≤340000000*e) : d≤2000000000*e := by
-- BEGIN_PROOF:shift
  grind
-- END_PROOF:shift

theorem separation (d h z lo tail : R) (hd : 17*d=100*h)
    (hz : lo≤z+tail) (hl : 1000*lo>348*d)
    (ht : 1000*tail≤8*d) : 2*h<z := by
-- BEGIN_PROOF:separation
  grind
-- END_PROOF:separation

theorem approx (h q e : R) (hh : 50000*h≤1) (hq : 0≤q)
    (he : q≤235000000000000*e) (hu : 2360000000000*e<h) :
    q<1 ∧ q<100*h*(1-q) := by
-- BEGIN_PROOF:approx
  have p := OrderedRing.mul_le_mul_of_nonneg_right hh hq
  grind
-- END_PROOF:approx

theorem bits (h e : R) (he : 0≤e) (p : 340000000*e<h) :
    2360000000000*e<8192*h := by
-- BEGIN_PROOF:bits
  grind
-- END_PROOF:bits

end order
end CompassCenter
#print axioms CompassCenter.residue
#print axioms CompassCenter.odd
#print axioms CompassCenter.shift
#print axioms CompassCenter.separation
#print axioms CompassCenter.approx
#print axioms CompassCenter.bits
