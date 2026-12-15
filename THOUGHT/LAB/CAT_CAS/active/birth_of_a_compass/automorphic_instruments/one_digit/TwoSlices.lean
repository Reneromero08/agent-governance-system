/- Local algebra and certificates for finite-wave recovery, Study 256.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify256.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for an ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace TwoSlices
open Std Lean.Grind

-- The two endpoint products can contain previously unknown quantities.
-- Every strictly interior product is already normalized by both ends.
variable {R : Type} [CommRing R]

theorem interior (a b hi lo x y : R) (hx : a=x*hi) (hy : b=y*lo) :
    a*b = (x*y)*(hi*lo) := by
-- BEGIN_PROOF:interior
  grind
-- END_PROOF:interior

theorem pivot (x y t : R) :
    (x+t^4*y)-(x+t^5*y) = t^4*(1-t)*y := by
-- BEGIN_PROOF:pivot
  grind
-- END_PROOF:pivot

theorem unique (x y z w t inv : R)
    (a : x+t^4*y=z+t^4*w) (b : x+t^5*y=z+t^5*w)
    (h : inv*(t^4*(1-t))=1) : x=z ∧ y=w := by
-- BEGIN_PROOF:unique
  have hy : t^4*(1-t)*y=t^4*(1-t)*w := by
    rw [← pivot x y t, ← pivot z w t, a, b]
  have hy' := congrArg (fun j => inv*j) hy
  have eq : y=w := by
    change inv*(t^4*(1-t)*y)=inv*(t^4*(1-t)*w) at hy'
    calc
      y = inv*(t^4*(1-t)*y) := by grind
      _ = inv*(t^4*(1-t)*w) := hy'
      _ = w := by grind
  grind
-- END_PROOF:unique

theorem residual (x y z w t delta : R) (h : delta=t^4*(1-t)) :
    ((x+t^4*y)-(z+t^4*w))-((x+t^5*y)-(z+t^5*w)) = delta*(y-w) := by
-- BEGIN_PROOF:residual
  grind
-- END_PROOF:residual

theorem midpoint (d q : R) (h : 4*q=d) :
    2*q-(-2*q)=d ∧ (2*q-q=0+q) ∧ (-2*q+q=0-q) := by
-- BEGIN_PROOF:midpoint
  grind
-- END_PROOF:midpoint

theorem balanced (a b u v h q : R) (e : 4*q=(a-b)*h)
    (c : 2*u=-(a+b)*h) (two : v*2=1) :
    u+a*h=2*q ∧ u+b*h= -2*q := by
-- BEGIN_PROOF:balanced
  have h1 : 2*(u+a*h)=2*(2*q) := by grind
  have h2 : 2*(u+b*h)=2*(-2*q) := by grind
  have h3 := congrArg (fun j => v*j) h1
  have h4 := congrArg (fun j => v*j) h2
  grind
-- END_PROOF:balanced

theorem factor (a b c : R) : c*a-c*b=c*(a-b) := by
-- BEGIN_PROOF:factor
  grind
-- END_PROOF:factor

theorem outer (u v e w : R) :
    w*((u+e)-(v+e))=w*(u-v) := by
-- BEGIN_PROOF:outer
  grind
-- END_PROOF:outer

theorem decode (x y u v : R) (s : x+y=u+v) (d : x-y=u-v) :
    2*x=2*u ∧ 2*y=2*v := by
-- BEGIN_PROOF:decode
  grind
-- END_PROOF:decode

theorem mixing (u v a b d t c s : R) :
    (a*u-b*v)*(s*d+c*t)+(a*v-b*u)*(s*d-c*t) =
    (a-b)*(u+v)*s*d+(a+b)*(u-v)*c*t := by
-- BEGIN_PROOF:mixing
  grind
-- END_PROOF:mixing

theorem moment (a b c : R) :
    (4*c^2-1)*(a^2+a*b+b^2-2)+(a*b+1)-2*c^2*(a+b)^2 =
      (2*c^2-1)*(a^2+b^2)+3-8*c^2 := by
-- BEGIN_PROOF:moment
  grind
-- END_PROOF:moment

section order
variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

theorem necessary (a b c d y z e : R)
    (ha : -e ≤ a-y ∧ a-y ≤ e) (hb : -e ≤ b-z ∧ b-z ≤ e)
    (hc : -e ≤ c-y ∧ c-y ≤ e) (hd : -e ≤ d-z ∧ d-z ≤ e) :
    (a-c)-(b-d) ≤ 4*e := by
-- BEGIN_PROOF:necessary
  grind
-- END_PROOF:necessary

theorem obstruction (x h y e : R) (h0 : 2*e < h) :
    y-x>e ∨ x+h-y>e := by
-- BEGIN_PROOF:obstruction
  grind
-- END_PROOF:obstruction
end order

set_option exponentiation.threshold 1500 in
theorem radix : (2:Nat)^1413 < 67^233 ∧ (67:Nat)^233 ≤ 2^1414 ∧
    (66:Nat)*6 < 400 ∧ (400:Nat) ≤ 67*6 := by
-- BEGIN_PROOF:radix
  decide
-- END_PROOF:radix
end TwoSlices
#print axioms TwoSlices.interior
#print axioms TwoSlices.pivot
#print axioms TwoSlices.unique
#print axioms TwoSlices.residual
#print axioms TwoSlices.midpoint
#print axioms TwoSlices.balanced
#print axioms TwoSlices.factor
#print axioms TwoSlices.outer
#print axioms TwoSlices.decode
#print axioms TwoSlices.mixing
#print axioms TwoSlices.moment
#print axioms TwoSlices.necessary
#print axioms TwoSlices.obstruction
#print axioms TwoSlices.radix
