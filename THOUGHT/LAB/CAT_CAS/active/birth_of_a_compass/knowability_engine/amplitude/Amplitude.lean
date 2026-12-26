/-
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B certify26.py --check
-/
import Std
set_option autoImplicit false
namespace E26

-- b, c, d and e already absorb their respective powers of the base step.
-- This is the integral identity after clearing 315 and any fixed-point unit.
theorem cancel_four (a b c d e : Int) :
    1024*(a+b+c+d+e) - 960*(a+2*b+4*c+8*d+16*e)
    +280*(a+4*b+16*c+64*d+256*e) - 30*(a+8*b+64*c+512*d+4096*e)
    +(a+16*b+256*c+4096*d+65536*e) = 315*a := by
-- BEGIN_PROOF:cancel_four
  omega
-- END_PROOF:cancel_four

theorem signed_bound (a b c d e t : Int)
    (ha : -t ≤ a ∧ a ≤ t) (hb : -t ≤ b ∧ b ≤ t)
    (hc : -t ≤ c ∧ c ≤ t) (hd : -t ≤ d ∧ d ≤ t)
    (he : -t ≤ e ∧ e ≤ t) :
    1024*a - 960*b + 280*c - 30*d + e ≤ 2295*t ∧
    -(2295*t) ≤ 1024*a - 960*b + 280*c - 30*d + e := by
-- BEGIN_PROOF:signed_bound
  omega
-- END_PROOF:signed_bound

-- A signed measure with zero mass and zero first moment is invisible to
-- all affine questions. Quadratic observations detect a nonzero second moment.
theorem chord {A : Type} [Lean.Grind.CommRing A] (l m h : A) :
    (h-m)*l + (m-l)*h = (h-l)*m := by
-- BEGIN_PROOF:chord
  grind
-- END_PROOF:chord

theorem chord_gap {A : Type} [Lean.Grind.CommRing A] (l m h : A) :
    (h-m)*(2*l*l-1) + (m-l)*(2*h*h-1) - (h-l)*(2*m*m-1)
      = 2*(h-l)*(m-l)*(h-m) := by
-- BEGIN_PROOF:chord_gap
  grind
-- END_PROOF:chord_gap

theorem compatible (r a b t : Int)
    (ha : a-r ≤ t) (hb : r-b ≤ t) : a-b ≤ 2*t := by
-- BEGIN_PROOF:compatible
  omega
-- END_PROOF:compatible

theorem transfer (r a b t : Int)
    (h : a = b) (ha : -t ≤ r-a ∧ r-a ≤ t) : -t ≤ r-b ∧ r-b ≤ t := by
-- BEGIN_PROOF:transfer
  rw [← h]
  exact ha
-- END_PROOF:transfer

end E26
