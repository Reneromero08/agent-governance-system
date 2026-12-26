/-
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B certify.py --check
-/
import Std
set_option autoImplicit false
namespace Critical
open Std Lean.Grind

variable {R : Type} [CommRing R]

def rel (a b c d : R) : R := a*d-b*c

theorem signed_scale (a b c d u v : R) :
    rel (u*a) (u*b) (v*c) (v*d) = u*v*rel a b c d := by
-- BEGIN_PROOF:signed_scale
  unfold rel
  grind
-- END_PROOF:signed_scale

theorem equal_line (a b u v : R) :
    rel (u*a) (u*b) (v*a) (v*b) = 0 := by
-- BEGIN_PROOF:equal_line
  unfold rel
  grind
-- END_PROOF:equal_line

theorem common_rotation (a b c d x y : R) (unit : x*x+y*y=1) :
    rel (x*a-y*b) (y*a+x*b) (x*c-y*d) (y*c+x*d) = rel a b c d := by
-- BEGIN_PROOF:common_rotation
  unfold rel
  grind
-- END_PROOF:common_rotation

theorem complement (a b c d : R) :
    rel a b c d * rel a b c d + (a*c+b*d)*(a*c+b*d) =
    (a*a+b*b)*(c*c+d*d) := by
-- BEGIN_PROOF:complement
  unfold rel
  grind
-- END_PROOF:complement

theorem advance (s c x y : R) (current : s*s+c*c=1) (step : x*x+y*y=1) :
    (s*x+c*y)*(s*x+c*y) + (s*x-c*y)*(s*x-c*y) =
    2*(x*x-y*y)*(s*s) + (1-(x*x-y*y)) := by
-- BEGIN_PROOF:advance
  grind
-- END_PROOF:advance

theorem centered (prev now next z : R) (eq : next+prev = 2*z*now+(1-z)) :
    (1-2*next) + (1-2*prev) = 2*z*(1-2*now) := by
-- BEGIN_PROOF:centered
  grind
-- END_PROOF:centered

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

theorem separation (a b x y z e : R) (l : a ≤ x) (u : y ≤ b)
    (gap : 2*e < a-b) (h : x-z ≤ e) : ¬ z-y ≤ e := by
-- BEGIN_PROOF:separation
  grind
-- END_PROOF:separation

theorem one_missing_dimension (x y z : R) (xy : x ≤ y) (yz : y ≤ z) :
    (z-x)*(z-x) = (y-x)*(y-x)+(z-y)*(z-y)+2*(y-x)*(z-y) ∧
    z-x = (z-y)+(y-x) ∧ 0 ≤ z-x := by
-- BEGIN_PROOF:one_missing_dimension
  grind
-- END_PROOF:one_missing_dimension

end Critical
