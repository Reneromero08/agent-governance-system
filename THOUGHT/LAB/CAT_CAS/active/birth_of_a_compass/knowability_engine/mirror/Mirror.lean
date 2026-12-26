/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
-/
import Std
set_option autoImplicit false
namespace Mirror
open Std Lean.Grind
variable {R : Type} [CommRing R]

-- Below and above can cancel the first defect but cannot cancel the second
-- when their slopes differ. The unnormalized weights are v and u.
theorem balance (u v r s : R) :
    v*(-u)+u*v=0 ∧ v*(-u*r)+u*(v*s)=u*v*(s-r) := by
-- BEGIN_PROOF:balance
  constructor <;> grind
-- END_PROOF:balance

-- Two in-field columns (a,a,b) and (c,c,d) can absorb (x,x,y)
-- after clearing their nonzero determinant.
theorem absorb (a b c d x y : R) :
    (d*x-c*y)*a+(a*y-b*x)*c=(a*d-b*c)*x ∧
    (d*x-c*y)*b+(a*y-b*x)*d=(a*d-b*c)*y := by
-- BEGIN_PROOF:absorb
  constructor <;> grind
-- END_PROOF:absorb

theorem reversal (x l k r : R) (h : r*l=k) :
    x^2*k-k=(1+x)*r*(x*l-l) := by
-- BEGIN_PROOF:reversal
  grind
-- END_PROOF:reversal

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

-- x and y are the two single-source defects. The separation hypotheses
-- include the two analytic bounds that must be established by domain.
theorem separate (x y r a d g w : R) (hd : 0 ≤ d) (hg : 0 ≤ g)
    (hw : 0 ≤ w) (hy : y=x*r)
    (sides : (x ≤ -d ∧ r ≤ a-g) ∨ (d ≤ x ∧ a+g ≤ r)) :
    d*g*w ≤ w*(y-a*x) := by
-- BEGIN_PROOF:separate
  have level : d*g ≤ y-a*x := by
    rcases sides with h|h
    · have t := OrderedRing.mul_le_mul_of_nonneg_right
        (show d ≤ -x by grind) hg
      have u := OrderedRing.mul_le_mul_of_nonneg_left
        (show g ≤ a-r by grind) (show 0 ≤ -x by grind)
      grind
    · have t := OrderedRing.mul_le_mul_of_nonneg_right h.1 hg
      have u := OrderedRing.mul_le_mul_of_nonneg_left
        (show g ≤ r-a by grind) (show 0 ≤ x by grind)
      grind
  have t := OrderedRing.mul_le_mul_of_nonneg_right level hw
  grind
-- END_PROOF:separate

theorem combine (terms : List (R × R)) (margin : R)
    (h : ∀ t ∈ terms, margin*t.1 ≤ t.2) :
    margin*(terms.map Prod.fst).sum ≤ (terms.map Prod.snd).sum := by
-- BEGIN_PROOF:combine
  induction terms with
  | nil => simp; grind
  | cons t ts ih =>
    have a := h t (by simp)
    have b := ih (by intro e he; exact h e (by simp [he]))
    simp only [List.map_cons, List.sum_cons]
    grind
-- END_PROOF:combine

theorem error (a e x y u v : R) (ha : 0 ≤ a)
    (hx : -e ≤ u-x ∧ u-x ≤ e) (hy : -e ≤ v-y ∧ v-y ≤ e) :
    -((1+a)*e) ≤ (v-a*u)-(y-a*x) ∧ (v-a*u)-(y-a*x) ≤ (1+a)*e := by
-- BEGIN_PROOF:error
  have s := OrderedRing.mul_le_mul_of_nonneg_left hx.1 ha
  have t := OrderedRing.mul_le_mul_of_nonneg_left hx.2 ha
  grind
-- END_PROOF:error

theorem mass_bound (s measured err gamma weight : R)
    (bound : gamma*weight ≤ s) (reading : -err ≤ measured-s ∧ measured-s ≤ err) :
    gamma*weight ≤ measured+err ∧
    (err+err < gamma*weight → err < measured) := by
-- BEGIN_PROOF:mass_bound
  grind
-- END_PROOF:mass_bound

end Mirror
