/- Algebra of disk matching, double roots and complex perturbations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify262.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
LEAN_OVERRIDE: user_requested
-/

import Std
set_option autoImplicit false
namespace CompassDisk
open Std Lean.Grind
variable {R : Type} [CommRing R]

theorem square (x : R) : x*x=x^2 := by
-- BEGIN_PROOF:square
  grind
-- END_PROOF:square

theorem half (x y : R) (h : 2*y=x*x) : 2*y=x^2 := by
-- BEGIN_PROOF:half
  grind
-- END_PROOF:half

theorem reverse (x y q : R) :
    (x-(1-q^2))^2+y^2-q^2*(x^2+y^2) = (1-q^2)*((x-1)^2+y^2-q^2) := by
-- BEGIN_PROOF:reverse
  grind
-- END_PROOF:reverse

theorem metric (x y u v : R) :
    (1-x*u-y*v)^2+(x*v-y*u)^2 =
    (x-u)^2+(y-v)^2+(1-x^2-y^2)*(1-u^2-v^2) := by
-- BEGIN_PROOF:metric
  grind
-- END_PROOF:metric

theorem chord (s d p : R) :
    (1+d)^2-(4*d+(1-s-d-2*p)*(1-s-d+2*p)) =
    s*(2*(1-s-d)+s)+4*p^2 := by
-- BEGIN_PROOF:chord
  grind
-- END_PROOF:chord

theorem mono (r t : R) : t*(1+r^2)-r*(1+t^2) = (t-r)*(1-r*t) := by
-- BEGIN_PROOF:mono
  grind
-- END_PROOF:mono

theorem pair (a b c d : Prop) (e : a ∨ b) (f : c ∨ d)
    (g : a ∨ c) (h : b ∨ d) : (a ∧ d) ∨ (b ∧ c) := by
-- BEGIN_PROOF:pair
  grind
-- END_PROOF:pair

theorem cubic (z a : R) :
    (z-a)^2*(z+2*a)-(z+a)^2*(z-2*a)=4*a^3 := by
-- BEGIN_PROOF:cubic
  grind
-- END_PROOF:cubic

theorem failure : (101:Nat)^3<162*20^3 ∧ 9^2*8=648 ∧ 162*4=648 := by
-- BEGIN_PROOF:failure
  decide
-- END_PROOF:failure

theorem difference (a b : R) :
    (a-b)*(a^2+a*b+b^2)=a^3-b^3 ∧ a^2+a*a+a^2=3*a^2 := by
-- BEGIN_PROOF:difference
  grind
-- END_PROOF:difference

theorem slope (a b u v h : R) (p : 2*a^2*h=b*u-a*v) :
    a*(v+2*a*h)=b*u := by
-- BEGIN_PROOF:slope
  grind
-- END_PROOF:slope

theorem price (c x y a : R) : c*x=y*(a*x)+(c-a*y)*x := by
-- BEGIN_PROOF:price
  grind
-- END_PROOF:price

theorem joint (x y : R) : (x+y)^2+(x-y)^2=2*(x^2+y^2) := by
-- BEGIN_PROOF:joint
  grind
-- END_PROOF:joint

end CompassDisk
#print axioms CompassDisk.square
#print axioms CompassDisk.half
#print axioms CompassDisk.reverse
#print axioms CompassDisk.metric
#print axioms CompassDisk.chord
#print axioms CompassDisk.mono
#print axioms CompassDisk.pair
#print axioms CompassDisk.cubic
#print axioms CompassDisk.failure
#print axioms CompassDisk.difference
#print axioms CompassDisk.slope
#print axioms CompassDisk.price
#print axioms CompassDisk.joint
