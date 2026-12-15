/- Clearance on the vertical diameter and sufficient extra precision.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh margin260.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 certify a finite wave zero count from bounded log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves a count of zeros on a selected contour
LEAN_OVERRIDE: user_requested
-/

import Std
set_option autoImplicit false
namespace CompassMargin
open Std Lean.Grind
variable {R : Type} [CommRing R]

theorem perp (x d : R) :
    (65*x+270*d)^2+(270*x-65*d)^2=(65^2+270^2)*(x^2+d^2) := by
-- BEGIN_PROOF:perp
  grind
-- END_PROOF:perp

theorem growth (p r m : R) : p*(m-r)+p*r=p*m := by
-- BEGIN_PROOF:growth
  grind
-- END_PROOF:growth

theorem offset (a b t : R) : (a*t)^2+(b*t)^2=(a^2+b^2)*t^2 := by
-- BEGIN_PROOF:offset
  grind
-- END_PROOF:offset

section order
variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

theorem linear (u z v h d : R) (ha : 100*u≥278*z-65*v)
    (hz : 278*z≥65*h+270*(65*d)) (hv : v≤h+11*d) (hd : d≥0) :
    100*u≥16800*d := by
-- BEGIN_PROOF:linear
  grind
-- END_PROOF:linear

theorem overlap (m e d : R) (hm : 100*m=168*d) (hc : m≤3696000000*e) :
    d≤2200000000*e := by
-- BEGIN_PROOF:overlap
  grind
-- END_PROOF:overlap

theorem depth (m e : R) (hm : 3696000000*e<m) (he : 0≤e) :
    92000000000*e<32*m ∧ 184000000000*e<64*m := by
-- BEGIN_PROOF:depth
  grind
-- END_PROOF:depth

theorem clear (m e z d : R) (h : 92000000000*e<m) (hz : m≤z+d)
    (hd : d≤92000000000*e) : z>0 := by
-- BEGIN_PROOF:clear
  grind
-- END_PROOF:clear

theorem automatic (m e z d : R) (h : 184000000000*e<m) (hz : m≤z+d)
    (hd : d≤92000000000*e) : z>d := by
-- BEGIN_PROOF:automatic
  grind
-- END_PROOF:automatic

end order

theorem price : (65:Nat)^2+270^2<278^2 ∧ 270*65-65*11≥16800 ∧
    32*3696000000>92000000000 := by
-- BEGIN_PROOF:price
  decide
-- END_PROOF:price

end CompassMargin
#print axioms CompassMargin.perp
#print axioms CompassMargin.growth
#print axioms CompassMargin.offset
#print axioms CompassMargin.linear
#print axioms CompassMargin.overlap
#print axioms CompassMargin.depth
#print axioms CompassMargin.clear
#print axioms CompassMargin.automatic
#print axioms CompassMargin.price
