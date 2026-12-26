/-
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B certify.py --check
-/
import Std
set_option autoImplicit false
namespace Expose
open Std Lean.Grind

-- Eight folded forms ax+by over F5 where a,b are both nonzero.
def a (i : Fin 8) : Nat := 1+i.val/4
def b (i : Fin 8) : Nat := 1+i.val%4
def hit (i : Fin 8) (x y : Nat) : Bool :=
  let z := (a i*x+b i*y)%5
  z == 2 || z == 3
def covered (i j : Fin 8) (x y : Nat) : Bool := hit i x y || hit j x y
def covers (i j : Fin 8) : Bool :=
  covered i j 1 0 && covered i j 0 1 && covered i j 1 1 && covered i j 1 4

-- (2,1) with (1,3), or (2,4) with (1,2). Both span one folded line.
theorem force (i j : Fin 8) : covers i j = true →
    (i = 4 ∧ j = 2) ∨ (i = 2 ∧ j = 4) ∨
    (i = 7 ∧ j = 1) ∨ (i = 1 ∧ j = 7) := by
-- BEGIN_PROOF:force
  revert i j
  decide
-- END_PROOF:force

variable {R : Type} [CommRing R]

theorem radial (t : R) (rel : t^2+t=1) :
    t+t^2=1 ∧ 2*t+(-1-t)*t^2=t := by
-- BEGIN_PROOF:radial
  constructor <;> grind
-- END_PROOF:radial

-- Counterfeit with three components. The fourth displayed coordinate separates.
theorem triangle (t : R) (rel : t^2+t=1) :
    t+t^4+t^3=1 ∧
    2*t+(-1-t)*t^4+(-1-t)*t^3=t ∧
    t*t+(-1-t)*t^4+2*t^3=t ∧
    t*t+(-1-t)*t^4+t*t^3-(-1-t)=5*t^2 := by
-- BEGIN_PROOF:triangle
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind
-- END_PROOF:triangle

-- A generic tangent certificate for the discovered quadratic relation.
theorem tangent (u v a b c p q : R)
    (left : u^2=a+b*u+c*p) (right : v^2=a+b*v+c*q) :
    (2*u-b)*(u-v)-c*(p-q)=(u-v)^2 := by
-- BEGIN_PROOF:tangent
  grind
-- END_PROOF:tangent

-- On a tesseract distance three is pure-blind even though it labels all modes.
theorem cube (a : R) :
    3*a*(-4) + a*4 = 4*a*(-2) ∧ 3*a*6+a*6-4*a*0=24*a := by
-- BEGIN_PROOF:cube
  constructor <;> grind
-- END_PROOF:cube

-- Supplying a second reading affine in the first one cannot repair an alias.
theorem affine (t x y z a b : R) (h : x=t*y+(1-t)*z) :
    a+b*x=t*(a+b*y)+(1-t)*(a+b*z) := by
-- BEGIN_PROOF:affine
  grind
-- END_PROOF:affine

end Expose
