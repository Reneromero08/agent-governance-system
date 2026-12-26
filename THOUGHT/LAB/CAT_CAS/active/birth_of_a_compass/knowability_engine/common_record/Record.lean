/-
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B certify21.py --check
-/
import Std
set_option autoImplicit false
namespace E21
open Std Lean.Grind

variable {A B C : Type}

theorem same_answer (f : A → B) (q : B → C) (x y : A) (h : f x = f y) :
    q (f x) = q (f y) := by
-- BEGIN_PROOF:same_answer
  rw [h]
-- END_PROOF:same_answer

theorem cannot_decide (f : A → B) (q : B → C) (g : A → C)
    (x y : A) (h : f x = f y) (diff : g x ≠ g y) :
    ¬(q (f x) = g x ∧ q (f y) = g y) := by
-- BEGIN_PROOF:cannot_decide
  intro ⟨hx, hy⟩
  exact diff (hx.symm.trans ((same_answer f q x y h).trans hy))
-- END_PROOF:cannot_decide

theorem balanced (x y z : Nat) (a : x ≤ 3) (b : y ≤ 3)
    (h : x+y+z=6) : (3-x)+(3-y)=z := by
-- BEGIN_PROOF:balanced
  omega
-- END_PROOF:balanced

theorem disjoint_open_classes (p n : Nat) (h : p+n ≤ 6) (l : 4 ≤ p) :
    ¬4 ≤ n := by
-- BEGIN_PROOF:disjoint_open_classes
  omega
-- END_PROOF:disjoint_open_classes

variable {R : Type} [CommRing R]

theorem missing_mass (a b c d e f : R) (h : a+b+c+d+e+f=1) :
    1-(a+b+c+d+e)=f := by
-- BEGIN_PROOF:missing_mass
  grind
-- END_PROOF:missing_mass

theorem weighted (u v x y x' y' : R) :
    (u*x+v*y)+(u*x'+v*y')=u*(x+x')+v*(y+y') := by
-- BEGIN_PROOF:weighted
  grind
-- END_PROOF:weighted

theorem centroid (a b c d e f : R) (h : a+b+c+d+e+f=1) :
    5-((5*a+f)+(5*b+f)+(5*c+f)+(5*d+f))=5*e+f := by
-- BEGIN_PROOF:centroid
  grind
-- END_PROOF:centroid

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

theorem threshold (x y z e : R) (h : 2*e < z)
    (pos : z-e ≤ x) (neg : y ≤ e) : 2*y < z ∧ z < 2*x := by
-- BEGIN_PROOF:threshold
  grind
-- END_PROOF:threshold

theorem interior (d : R) (h : 60*d < 1) : 5*(8*d) < 1-20*d := by
-- BEGIN_PROOF:interior
  grind
-- END_PROOF:interior

end E21
