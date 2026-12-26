/-
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B certify23.py --check
-/
import Std
set_option autoImplicit false
namespace E23

open Lean.Grind

theorem covariance {R : Type} [CommRing R] (t x y u v : R) :
    (t*x*u + (1-t)*y*v) - (t*x + (1-t)*y)*(t*u + (1-t)*v)
      = t*(1-t)*(x-y)*(u-v) := by
-- BEGIN_PROOF:covariance
  grind
-- END_PROOF:covariance

theorem two_mode_loss {R : Type} [CommRing R] (t : R) :
    1 - (t*t + (1-t)*(1-t)) = 2*t*(1-t) := by
-- BEGIN_PROOF:two_mode_loss
  grind
-- END_PROOF:two_mode_loss

theorem missing_contrast : ∀ k : Fin 34,
    (25*(k.val+1)) % 69 ≠ 0 ∧ (43*(k.val+1)) % 69 ≠ 0 := by
-- BEGIN_PROOF:missing_contrast
  decide
-- END_PROOF:missing_contrast

theorem doubled_classes : (2*17)%69 = 34 ∧ 69 - (2*30)%69 = 9 := by
-- BEGIN_PROOF:doubled_classes
  decide
-- END_PROOF:doubled_classes

theorem equal_columns {R : Type} [CommRing R] (a b l r t : R) (h : a=b) :
    a*(l+t) + b*(r-t) = a*l + b*r := by
-- BEGIN_PROOF:equal_columns
  grind
-- END_PROOF:equal_columns

theorem floor (x observed e f : Int) (lo : x - observed ≤ e)
    (hi : observed - x ≤ e) (gap : 2*e < f) (promise : x=0 ∨ f ≤ x) :
    0 < x ↔ f < 2*observed := by
-- BEGIN_PROOF:floor
  omega
-- END_PROOF:floor

end E23
