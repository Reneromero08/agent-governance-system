/- The folded sensor and the two-world obstruction.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify258.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 derive and test the sample cost of recovering prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace CompassSample
open Std Lean.Grind
variable {R : Type} [CommRing R]

theorem chebyshev (x : R) :
    (x^4-3*x^2+1)*((x^5-4*x^3+3*x)-(x^3-2*x)) =
    x^9-8*x^7+21*x^5-20*x^3+5*x := by
-- BEGIN_PROOF:chebyshev
  grind
-- END_PROOF:chebyshev

theorem ramified (r a b c : R) :
    (r^4*a)*(r^5*b-r^2*(r^3*c))=r^9*(a*(b-c)) := by
-- BEGIN_PROOF:ramified
  grind
-- END_PROOF:ramified

theorem halo (a b t : R) :
    (1+a)*(1+b)-t=1+(a+b+(a*b-t)) := by
-- BEGIN_PROOF:halo
  grind
-- END_PROOF:halo

theorem inverse (f g x : R) (h : f*x=1) :
    g*x-1=-(f-g)*x := by
-- BEGIN_PROOF:inverse
  grind
-- END_PROOF:inverse

theorem cancel (a b r u : R) :
    (1+r*(a+b)+r^2*u)-(1+r*a)=r*b+r^2*u := by
-- BEGIN_PROOF:cancel
  grind
-- END_PROOF:cancel

theorem discharge (u v : R) : (u+v)^2+(u-v)^2=2*(u^2+v^2) := by
-- BEGIN_PROOF:discharge
  grind
-- END_PROOF:discharge

theorem square (x y r : R) (h : x=y*r) : x*x=y*y*(r*r) := by
-- BEGIN_PROOF:square
  grind
-- END_PROOF:square

theorem charge (a b gain : R) (h : 2*b=a) :
    2*(b-gain)=a-2*gain := by
-- BEGIN_PROOF:charge
  grind
-- END_PROOF:charge

section order
variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

theorem gain (r e : R) (h : 0 ≤ r ∧ r ≤ 2*e) :
    -e ≤ r-e ∧ r-e ≤ e := by
-- BEGIN_PROOF:gain
  grind
-- END_PROOF:gain

theorem direction (a b r : R)
    (h : a=r ∨ a= -r ∨ b=r ∨ b= -r) :
    a+b≥r ∨ a+b≤ -r ∨ a-b≥r ∨ a-b≤ -r := by
-- BEGIN_PROOF:direction
  grind
-- END_PROOF:direction

theorem loss (p q x e : R) (h : p-q > 2*e) :
    p-x>e ∨ x-q>e := by
-- BEGIN_PROOF:loss
  grind
-- END_PROOF:loss

theorem step (x y v j t : R) (h : x≤j+y+t) (h' : 100000*j≤99999*(v-y)) :
    100000*x ≤ 99999*v+y+100000*t := by
-- BEGIN_PROOF:step
  grind
-- END_PROOF:step

theorem stop (x t v : R) (h : 100000*x≤99999*v+100000*t)
    (ht : 100000*t≤v) : x≤v := by
-- BEGIN_PROOF:stop
  grind
-- END_PROOF:stop

end order

theorem rates :
    (661695:Nat)*100 < 35*1936217 ∧
    (4001:Nat)*(24000000-2601)^2 ≥ 4000*24000000^2 ∧
    (30001:Nat)*2>2*30000 ∧ 24*10240=5*49152 := by
-- BEGIN_PROOF:rates
  decide
-- END_PROOF:rates

set_option exponentiation.threshold 1500 in
theorem floorBits :
    (2:Nat)^1413 < 67^233 ∧ (67:Nat)^221*68^10*69*74 ≤ 2^1414 := by
-- BEGIN_PROOF:floorBits
  decide
-- END_PROOF:floorBits

end CompassSample
#print axioms CompassSample.chebyshev
#print axioms CompassSample.ramified
#print axioms CompassSample.halo
#print axioms CompassSample.inverse
#print axioms CompassSample.cancel
#print axioms CompassSample.discharge
#print axioms CompassSample.square
#print axioms CompassSample.charge
#print axioms CompassSample.gain
#print axioms CompassSample.direction
#print axioms CompassSample.loss
#print axioms CompassSample.step
#print axioms CompassSample.stop
#print axioms CompassSample.rates
#print axioms CompassSample.floorBits
