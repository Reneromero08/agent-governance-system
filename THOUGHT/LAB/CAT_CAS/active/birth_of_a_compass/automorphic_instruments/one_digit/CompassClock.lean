/- Finite reconstruction, weighted residuals and the complex plane.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify259.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 derive and test the sample cost of recovering prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace CompassClock
open Std Lean.Grind
variable {R : Type} [CommRing R]

theorem ladder (f y v w z d c : R) (h : (1-d*z+c*z^2)*f=1-v*w+c*y*z*w) :
    (1-d*z+c*z^2)*(f+v*w)=1-(d*v-c*y)*(z*w)+c*v*z*(z*w) := by
-- BEGIN_PROOF:ladder
  grind
-- END_PROOF:ladder

theorem factor (a b t d e : R) (h : d*b=1+e) :
    d*((1+a)*b-t)=(1+a)*(1+e)-d*t := by
-- BEGIN_PROOF:factor
  grind
-- END_PROOF:factor

theorem coordinate (a b c d : R) : a*b-c*d=(a-c)*b+c*(b-d) := by
-- BEGIN_PROOF:coordinate
  grind
-- END_PROOF:coordinate

theorem endTerm (a b c x y z d : R) :
    a*(b-d*c)-x*(y-d*z)=(a-x)*(b-d*c)+x*((b-y)-d*(c-z)) := by
-- BEGIN_PROOF:endTerm
  grind
-- END_PROOF:endTerm

theorem logRatio (f g r : R) (h : f*r=1) : 1-(f-g)*r=g*r := by
-- BEGIN_PROOF:logRatio
  grind
-- END_PROOF:logRatio

theorem residual (x y z g c e : R) (h : g*c=1) (h' : z=g*(x-y)+e) :
    y+c*z-x=c*e := by
-- BEGIN_PROOF:residual
  grind
-- END_PROOF:residual

theorem center (x y u v g : R) (h : u+v=0) : u*(x+g)+v*(y+g)=u*x+v*y := by
-- BEGIN_PROOF:center
  grind
-- END_PROOF:center

theorem evenGain (x u : R) (h : 128*u=x) : 8224*x+8064*u=8287*x := by
-- BEGIN_PROOF:evenGain
  grind
-- END_PROOF:evenGain

theorem debit (noise leak : R) : (noise+leak)-noise=leak := by
-- BEGIN_PROOF:debit
  grind
-- END_PROOF:debit

theorem adjust (total corrected : R) (h : 8287*corrected=8224*total) :
    8287*(total-corrected)=63*total := by
-- BEGIN_PROOF:adjust
  grind
-- END_PROOF:adjust

theorem relative (a b c d : R) : a*b-c*d=c*(b-d)+b*(a-c) := by
-- BEGIN_PROOF:relative
  grind
-- END_PROOF:relative

theorem same (x y c : R) : (x+c)-(y+c)=x-y := by
-- BEGIN_PROOF:same
  grind
-- END_PROOF:same

theorem reflect (a b c d : R) : (-a)*b+(-c)*d= -(a*b+c*d) := by
-- BEGIN_PROOF:reflect
  grind
-- END_PROOF:reflect

theorem angleDisk (x y u v : R) :
    (x*y-u*v)^2+(x*v+u*y)^2=(x^2+u^2)*(y^2+v^2) := by
-- BEGIN_PROOF:angleDisk
  grind
-- END_PROOF:angleDisk

section order
variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

theorem twoWorlds (a b z e : R) (h : a-b>2*e) : a-z>e ∨ z-b>e := by
-- BEGIN_PROOF:twoWorlds
  grind
-- END_PROOF:twoWorlds

end order

theorem sites : (10240:Nat)+2*2^20-2=2107390 ∧ (2107390:Nat)*24=50577360 := by
-- BEGIN_PROOF:sites
  decide
-- END_PROOF:sites

theorem window : (8224:Nat)*128+8064=8287*128 ∧ (8287:Nat)>8224 := by
-- BEGIN_PROOF:window
  decide
-- END_PROOF:window

end CompassClock
#print axioms CompassClock.ladder
#print axioms CompassClock.factor
#print axioms CompassClock.coordinate
#print axioms CompassClock.endTerm
#print axioms CompassClock.logRatio
#print axioms CompassClock.residual
#print axioms CompassClock.center
#print axioms CompassClock.evenGain
#print axioms CompassClock.debit
#print axioms CompassClock.adjust
#print axioms CompassClock.relative
#print axioms CompassClock.same
#print axioms CompassClock.reflect
#print axioms CompassClock.angleDisk
#print axioms CompassClock.twoWorlds
#print axioms CompassClock.sites
#print axioms CompassClock.window
