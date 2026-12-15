/- Matching an isolated pair of complex zeros under adversarial errors.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify261.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
LEAN_OVERRIDE: user_requested
-/

import Std
set_option autoImplicit false
namespace CompassResolve
open Std Lean.Grind
variable {R : Type} [CommRing R]

theorem square (x y : R) : (x+y)^2=x*x+2*x*y+y*y := by
-- BEGIN_PROOF:square
  grind
-- END_PROOF:square

theorem shift (h d : R) (p : 21*d=200*(h*h)) : 21*d=200*h^2 := by
-- BEGIN_PROOF:shift
  grind
-- END_PROOF:shift

theorem turn (x y : R) : (x+y)^2+(y-x)^2=2*(x^2+y^2) := by
-- BEGIN_PROOF:turn
  grind
-- END_PROOF:turn

theorem pair (a b c d : Prop) (e : a ∨ b) (f : c ∨ d)
    (g : a ∨ c) (h : b ∨ d) : (a ∧ d) ∨ (b ∧ c) := by
-- BEGIN_PROOF:pair
  grind
-- END_PROOF:pair

theorem constants : (35:Nat)^2+8^2 ≤ 36^2 ∧ (133:Nat)^2*244>4200000 ∧
    8*42828750000=729*470000000 ∧ 42828750000<256*210000000 := by
-- BEGIN_PROOF:constants
  decide
-- END_PROOF:constants

section order
variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

theorem overlap (u d e : R) (s : 21*d=200*u) (p : u≤210000000*e) :
    d≤2000000000*e := by
-- BEGIN_PROOF:overlap
  grind
-- END_PROOF:overlap

theorem cross (u d v c : R) (hu : 0<u) (s : 21*d=200*u)
    (hv : 1000*v≥244*d) (hc : 10000*c≥17689*v) : c>4*u := by
-- BEGIN_PROOF:cross
  grind
-- END_PROOF:cross

theorem matching (a t l r : R) (hl : 0≤l) (ha : 36*a≥35) (ht : 9*t≤2)
    (p : a*l≤r+t*l) : 3*l≤4*r := by
-- BEGIN_PROOF:matching
  have pa : 0≤(36*a-35)*l := OrderedRing.mul_nonneg (by grind) hl
  have pt : 0≤(2-9*t)*l := OrderedRing.mul_nonneg (by grind) hl
  grind
-- END_PROOF:matching

theorem slack (r h l : R) (hp : 0<h) (hpr : 27*r=20*h)
    (p : 3*l≤4*r) : l<h := by
-- BEGIN_PROOF:slack
  grind
-- END_PROOF:slack

theorem reserve (v u e : R) (p : 729*v=400*u) (s : 42828750000*e<u) :
    47000000000*e<2*v := by
-- BEGIN_PROOF:reserve
  grind
-- END_PROOF:reserve

theorem bits (u e : R) (he : 0≤e) (p : 210000000*e<u) :
    42828750000*e<256*u := by
-- BEGIN_PROOF:bits
  grind
-- END_PROOF:bits

end order
end CompassResolve
#print axioms CompassResolve.square
#print axioms CompassResolve.shift
#print axioms CompassResolve.turn
#print axioms CompassResolve.pair
#print axioms CompassResolve.constants
#print axioms CompassResolve.overlap
#print axioms CompassResolve.cross
#print axioms CompassResolve.matching
#print axioms CompassResolve.slack
#print axioms CompassResolve.reserve
#print axioms CompassResolve.bits
