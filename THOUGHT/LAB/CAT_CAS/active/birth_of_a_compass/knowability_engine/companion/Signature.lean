/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
-/
import Std
set_option autoImplicit false
namespace Signature
open Std Lean.Grind

variable {R : Type} [CommRing R]

-- A normalized local Euler recurrence and a primitive-line sum imply a
-- coefficient defect independent of the unknown amplitude x.
theorem defect (x y p chi b d : R) (h : y=x*x-chi)
    (hp : b=x-x) (hs : d=y-x*x+p) :
    y-x*x = -chi ∧ d-b*b = p-chi ∧ (d-b*b)-(y-x*x)=p := by
-- BEGIN_PROOF:defect
  grind
-- END_PROOF:defect

-- Both source and restriction share the odd part. For p=2, chi=1.
theorem square_gaps (x y b d : R) (h : y=x*x-1)
    (hp : b=x-x) (hs : d=y-x*x+2) : x-b=x ∧ y-d=x*x-2 := by
-- BEGIN_PROOF:square_gaps
  grind
-- END_PROOF:square_gaps

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

theorem separation (x : R) : 1 ≤ x ∨ x ≤ -1 ∨ x*x-2 ≤ -1 := by
-- BEGIN_PROOF:separation
  by_cases a : 1 ≤ x
  · exact Or.inl a
  by_cases b : x ≤ -1
  · exact Or.inr (Or.inl b)
  have u : 0 ≤ 1-x := by grind
  have v : 0 ≤ 1+x := by grind
  have t := OrderedRing.mul_nonneg u v
  have e : (1-x)*(1+x)=1-x*x := by grind
  grind
-- END_PROOF:separation

theorem no_common_reading (x e a b : R) (h : e+e < 1)
    (f : -e ≤ a-x ∧ a-x ≤ e ∧ -e ≤ b-(x*x-1) ∧ b-(x*x-1) ≤ e)
    (g : -e ≤ a ∧ a ≤ e ∧ -e ≤ b-1 ∧ b-1 ≤ e) : False := by
-- BEGIN_PROOF:no_common_reading
  have := separation x
  grind
-- END_PROOF:no_common_reading

end Signature
