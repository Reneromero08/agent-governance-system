/- The last shared projection, product curvature and the sign of the stopping reserve.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh jointproof259.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 derive and test the sample cost of recovering prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace CompassJoint
open Std Lean.Grind
variable {R : Type} [CommRing R]

theorem productRule (a b c x y z : R) :
    a*x-2*b*y+c*z = y*(a-2*b+c)+b*(x-2*y+z)+(a-b)*(x-y)+(c-b)*(z-y) := by
-- BEGIN_PROOF:productRule
  grind
-- END_PROOF:productRule

theorem corner (x : R) : x^2-(x-1)^2=2*x-1 := by
-- BEGIN_PROOF:corner
  grind
-- END_PROOF:corner

theorem cross (x y u v : R) :
    (x*u+y*v)^2+(x*v-y*u)^2=(x^2+y^2)*(u^2+v^2) := by
-- BEGIN_PROOF:cross
  grind
-- END_PROOF:cross

theorem integrate (a b c x y z : R) :
    a*(y-2*x)+b*(x-2*y+z)+c*(y-2*z)=x*(b-2*a)+y*(a-2*b+c)+z*(b-2*c) := by
-- BEGIN_PROOF:integrate
  grind
-- END_PROOF:integrate

section order
variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

theorem advance (p q s t w : R) (h : 100000*p≤100000*q+99999*w+100000*s)
    (hq : 100000*q≤99999*(t-w)) : 100000*p≤99999*t+100000*s := by
-- BEGIN_PROOF:advance
  grind
-- END_PROOF:advance

theorem terminal (p q n t w s : R) (h : 100000*p≤100000*q+99999*w+100000*s)
    (hn : 100000*n≤99999*(t-w)) (hs : 100000*s≤t) : p≤q+t-n := by
-- BEGIN_PROOF:terminal
  grind
-- END_PROOF:terminal

theorem drop (a b : R) (ha : 1≤a) (hb : a≤b) : a≤2*a-1 ∧ 2*a-1≤2*b-1 := by
-- BEGIN_PROOF:drop
  grind
-- END_PROOF:drop

theorem below (x : R) (h : 1000000000000000000*x≤20166311424504040) : 100*x≤3 := by
-- BEGIN_PROOF:below
  grind
-- END_PROOF:below

end order
end CompassJoint
#print axioms CompassJoint.productRule
#print axioms CompassJoint.corner
#print axioms CompassJoint.cross
#print axioms CompassJoint.integrate
#print axioms CompassJoint.advance
#print axioms CompassJoint.terminal
#print axioms CompassJoint.drop
#print axioms CompassJoint.below
