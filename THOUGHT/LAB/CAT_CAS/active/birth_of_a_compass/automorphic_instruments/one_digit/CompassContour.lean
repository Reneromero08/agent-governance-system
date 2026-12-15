/- Exact identities for contour prices, the tangent perturbation and the incompatible replies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify260.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 certify a finite wave zero count from bounded log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves a count of zeros on a selected contour
LEAN_OVERRIDE: user_requested
-/

import Std
set_option autoImplicit false
namespace CompassContour
open Std Lean.Grind
variable {R : Type} [CommRing R]

theorem square (h : R) : (2*h)^2=4*(h*h) := by
-- BEGIN_PROOF:square
  grind
-- END_PROOF:square

theorem eighth (z c : R) (h : 8*c=z) : 4*(2*c)=z := by
-- BEGIN_PROOF:eighth
  grind
-- END_PROOF:eighth

theorem bow (x h : R) : h^2-4*x*(h-x)=(h-2*x)^2 := by
-- BEGIN_PROOF:bow
  grind
-- END_PROOF:bow

theorem chord (x y i j : R) :
    (x^2+y^2)*(i^2+j^2)-(x*i+y*j)^2=(x*j-y*i)^2 := by
-- BEGIN_PROOF:chord
  grind
-- END_PROOF:chord

theorem secant (x y u v : R) : x*(v-y)-y*(u-x)=x*v-y*u := by
-- BEGIN_PROOF:secant
  grind
-- END_PROOF:secant

theorem centering (p a b m g : R) :
    p*(a+g)-m*(b+g)-(p*a-m*b)=(p-m)*g := by
-- BEGIN_PROOF:centering
  grind
-- END_PROOF:centering

theorem dual (a b c d u v x y : R) :
    u*(a*x+b*y)+v*(c*x+d*y)=(u*a+v*c)*x+(u*b+v*d)*y := by
-- BEGIN_PROOF:dual
  grind
-- END_PROOF:dual

theorem iterate (m a : R) : (1-m)*(a+m*a+m^2*a+m^3*a)=a-m^4*a := by
-- BEGIN_PROOF:iterate
  grind
-- END_PROOF:iterate

theorem corner (a : R) : (a-1)^2-2*a^2+(a+1)^2=2 := by
-- BEGIN_PROOF:corner
  grind
-- END_PROOF:corner

theorem cramer (a b c d x y : R) :
    a*(x*d-b*y)+b*(a*y-c*x)=(a*d-b*c)*x ∧
    c*(x*d-b*y)+d*(a*y-c*x)=(a*d-b*c)*y := by
-- BEGIN_PROOF:cramer
  grind
-- END_PROOF:cramer

theorem tangent (x y r d : R) (h : x^2+y^2=2*r*x) :
    r*((x+d)^2+y^2)=(r+d)*(x^2+y^2)+r*d^2 := by
-- BEGIN_PROOF:tangent
  grind
-- END_PROOF:tangent

theorem radius (x r : R) : 2*x*r-x^2=r^2-(x-r)^2 := by
-- BEGIN_PROOF:radius
  grind
-- END_PROOF:radius

section order
variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

theorem posterior (q t e w g : R) (h : q≤t+e+w) (hw : w≤g-e) : q≤t+g := by
-- BEGIN_PROOF:posterior
  grind
-- END_PROOF:posterior

theorem clear (l m d r : R) (h : d>m+r) (hl : l≥d-m) : l>r := by
-- BEGIN_PROOF:clear
  grind
-- END_PROOF:clear

theorem shared (x y z e : R) (a : -e≤x-z) (b : x-z≤e)
    (c : -e≤y-z) (d : y-z≤e) : x-y≤2*e ∧ y-x≤2*e := by
-- BEGIN_PROOF:shared
  grind
-- END_PROOF:shared

end order

theorem twoCounts (n k : Nat) : k≠n ∨ k≠n+1 := by
-- BEGIN_PROOF:twoCounts
  omega
-- END_PROOF:twoCounts

theorem bill : (76:Nat)*10240=778240 ∧ 778240*27=21012480 := by
-- BEGIN_PROOF:bill
  decide
-- END_PROOF:bill

end CompassContour
#print axioms CompassContour.square
#print axioms CompassContour.eighth
#print axioms CompassContour.bow
#print axioms CompassContour.chord
#print axioms CompassContour.secant
#print axioms CompassContour.centering
#print axioms CompassContour.dual
#print axioms CompassContour.iterate
#print axioms CompassContour.corner
#print axioms CompassContour.cramer
#print axioms CompassContour.tangent
#print axioms CompassContour.radius
#print axioms CompassContour.posterior
#print axioms CompassContour.clear
#print axioms CompassContour.shared
#print axioms CompassContour.twoCounts
#print axioms CompassContour.bill
