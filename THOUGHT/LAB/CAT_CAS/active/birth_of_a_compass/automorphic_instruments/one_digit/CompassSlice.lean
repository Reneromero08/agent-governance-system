/- Algebra for a signed Fejer frame, a log error budget and a finite mean code.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify257.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace CompassSlice
open Std Lean.Grind
variable {R : Type} [CommRing R]

theorem disk (r x y : R) :
    r*((1+x)^2+y^2)-((x+r)^2+y^2)=(1-r)*(r-(x^2+y^2)) := by
-- BEGIN_PROOF:disk
  grind
-- END_PROOF:disk

theorem center (a b g m : R) : (a+g)-(m+g)-(b-m)=a-b := by
-- BEGIN_PROOF:center
  grind
-- END_PROOF:center

theorem scale (a b c : R) :
    2*((4*c^2-1)*(a^2+a*b+b^2-2)+(a*b+1)) -
    2*(3-8*c^2) - (6*c^2-1)*(a+b)^2 = (2*c^2-1)*(a-b)^2 := by
-- BEGIN_PROOF:scale
  grind
-- END_PROOF:scale

theorem sumline (a b u v s c t d : R) :
    (a*u-b*v)*(s*d+c*t)+(a*v-b*u)*(s*d-c*t) =
    (a-b)*s*d*(u+v)+(a+b)*c*t*(u-v) := by
-- BEGIN_PROOF:sumline
  grind
-- END_PROOF:sumline

theorem splitError (s t a b : R) :
    s*t-a*b=s*(t-b)+b*(s-a) := by
-- BEGIN_PROOF:splitError
  grind
-- END_PROOF:splitError

theorem price (k a b e : R) (h : k=a+b) : k*e=a*e+b*e := by
-- BEGIN_PROOF:price
  grind
-- END_PROOF:price

theorem combine (d z r : R) (h : 2*r=2*z+d) :
    2*(r-z)=d := by
-- BEGIN_PROOF:combine
  grind
-- END_PROOF:combine

section order
variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

theorem fit (m d r x y : R)
    (hm : -m ≤ x ∧ x ≤ m) (hd : -d ≤ y ∧ y ≤ d) (hr : 2*r=2*m+d) :
    -2*r ≤ 2*x+y ∧ 2*x+y ≤ 2*r ∧ -2*r ≤ 2*x-y ∧ 2*x-y ≤ 2*r := by
-- BEGIN_PROOF:fit
  grind
-- END_PROOF:fit

theorem midpoint (a b m e : R) (h : 2*m=a+b)
    (he : -2*e ≤ a-b ∧ a-b ≤ 2*e) :
    -e ≤ m-a ∧ m-a ≤ e ∧ -e ≤ m-b ∧ m-b ≤ e := by
-- BEGIN_PROOF:midpoint
  grind
-- END_PROOF:midpoint

theorem obstruction (x y z e : R) (h : 2*e<x-y) :
    x-z>e ∨ z-y>e := by
-- BEGIN_PROOF:obstruction
  grind
-- END_PROOF:obstruction

theorem centered (a b d g e : R)
    (ha : -e ≤ a-g ∧ a-g ≤ e) (hb : -e ≤ b-g ∧ b-g ≤ e)
    (h : d=a-b) : -2*e ≤ d ∧ d ≤ 2*e := by
-- BEGIN_PROOF:centered
  grind
-- END_PROOF:centered

theorem contract (old next q e v t : R)
    (h : next ≤ q*old+v) (m : v ≤ (1-q)*e)
    (c : q*(old-e) ≤ t) : next ≤ e+t := by
-- BEGIN_PROOF:contract
  grind
-- END_PROOF:contract

theorem tail (e r x : R)
    (h : 2*x ≤ 9*e) (b : 50*r ≤ e) : 25*(x+r) ≤ 113*e := by
-- BEGIN_PROOF:tail
  grind
-- END_PROOF:tail
end order

theorem constants :
    (3745:Nat)*25 < 5232*18 ∧ (25875:Nat)*2 < 5948*9 ∧
    (7:Nat)*18^117*10^7*2^33*50 ≤ 8*25^117*95 := by
-- BEGIN_PROOF:constants
  decide
-- END_PROOF:constants

theorem walls :
    (112:Nat)*10^7*2^26 < 95*10^15 ∧
    (864:Nat)*10^7*2^30 < 95*10^17 ∧
    (30001:Nat)*2>2*30000 := by
-- BEGIN_PROOF:walls
  decide
-- END_PROOF:walls

set_option exponentiation.threshold 1500 in
theorem radix :
    (2:Nat)^1413 < 67^233 ∧ (67:Nat)^215*68^16*69*74 ≤ 2^1414 ∧
    (400:Nat)>66*6 := by
-- BEGIN_PROOF:radix
  decide
-- END_PROOF:radix
end CompassSlice
#print axioms CompassSlice.disk
#print axioms CompassSlice.center
#print axioms CompassSlice.scale
#print axioms CompassSlice.sumline
#print axioms CompassSlice.splitError
#print axioms CompassSlice.price
#print axioms CompassSlice.combine
#print axioms CompassSlice.fit
#print axioms CompassSlice.midpoint
#print axioms CompassSlice.obstruction
#print axioms CompassSlice.centered
#print axioms CompassSlice.contract
#print axioms CompassSlice.tail
#print axioms CompassSlice.constants
#print axioms CompassSlice.walls
#print axioms CompassSlice.radix
