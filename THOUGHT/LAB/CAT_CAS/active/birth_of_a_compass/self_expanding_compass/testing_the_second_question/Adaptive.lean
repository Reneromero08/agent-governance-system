/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, locate the exact confidence boundary under adaptive acquisition
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed permutations with uniform frames and complete conjugation replies
-/
import Std
set_option autoImplicit false

namespace Adaptive

variable {X : Type}

theorem sumBound (xs : List X) (a b : X → Int) (h : ∀ x, a x ≤ b x) :
    (xs.map a).sum ≤ (xs.map b).sum := by
-- BEGIN_PROOF:sumBound
  induction xs with
  | nil => exact Int.le_refl _
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons]
    exact Int.add_le_add (h x) ih
-- END_PROOF:sumBound

-- X can hold the entire history. A stopped branch takes a singleton step.
def bill (q : X → Int) (split : Nat → X → List X) : Nat → X → Int
  | 0, x => q x
  | n+1, x => ((split n x).map (bill q split n)).sum

theorem adaptive (q : X → Int) (split : Nat → X → List X)
    (step : ∀ n x, ((split n x).map q).sum ≤ q x) (n : Nat) (x : X) :
    bill q split n x ≤ q x := by
-- BEGIN_PROOF:adaptive
  induction n generalizing x with
  | zero => exact Int.le_refl _
  | succ n ih =>
    exact Int.le_trans (sumBound (split n x) _ _ ih) (step n x)
-- END_PROOF:adaptive

theorem facet (u v w z : Int) (bound : z ≤ 0) (counts : z = u - v - 3 * w) :
    u - v ≤ 3 * w := by
-- BEGIN_PROOF:facet
  omega
-- END_PROOF:facet

#print axioms sumBound
#print axioms adaptive
#print axioms facet
end Adaptive
