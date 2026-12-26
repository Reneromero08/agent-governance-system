/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
-/
import Std
set_option autoImplicit false
namespace Transfer
open Std Lean.Grind
variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R]

-- Any pair of coordinates with these error bounds. Independent of the
-- arithmetic or diffusion model and of the method used to obtain the pair.
theorem box (x y a b m e f : R) (hx : -m ≤ x ∧ x ≤ m)
    (ha : -e ≤ a-x ∧ a-x ≤ e) (hb : -f ≤ b-y ∧ b-y ≤ f) :
    -(f+e*(m+m+e)) ≤ (b-a*a)-(y-x*x) ∧
    (b-a*a)-(y-x*x) ≤ f+e*(m+m+e) := by
-- BEGIN_PROOF:box
  have p : 0 ≤ e-(a-x) := by grind
  have q : 0 ≤ e+(a-x) := by grind
  have s : 0 ≤ (m+m+e)-(a+x) := by grind
  have t : 0 ≤ (m+m+e)+(a+x) := by grind
  have ps := OrderedRing.mul_nonneg p s
  have pt := OrderedRing.mul_nonneg p t
  have qs := OrderedRing.mul_nonneg q s
  have qt := OrderedRing.mul_nonneg q t
  grind
-- END_PROOF:box

theorem margin (d v gap err : R) (hd : d ≤ -gap ∨ gap ≤ d)
    (he : -err ≤ v-d ∧ v-d ≤ err) (h : err < gap) :
    (d < 0 ∧ v < 0) ∨ (0 < d ∧ 0 < v) := by
-- BEGIN_PROOF:margin
  grind
-- END_PROOF:margin

end Transfer
