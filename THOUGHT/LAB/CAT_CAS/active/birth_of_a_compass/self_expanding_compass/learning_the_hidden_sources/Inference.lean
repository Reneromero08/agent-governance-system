/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct competing predictors of a changing source from paid observations and use them to choose a search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with one hidden response per search and a supplied forecasting grammar
-/
import Std
set_option autoImplicit false

namespace Inference

-- If every nontrivial silent move costs more than ten, two
-- equivalent recipes with at most five inputs must coincide.
theorem unique {A R : Type} (read : A → R) (merge : A → A → A) (cost : A → Nat)
    (bounded : ∀ a b, cost (merge a b) ≤ cost a + cost b)
    (gap : ∀ a b, read a = read b → a ≠ b → 10 < cost (merge a b))
    (x y : A) (p : cost x ≤ 5) (q : cost y ≤ 5) (h : read x = read y) :
    x = y := by
-- BEGIN_PROOF:unique
  by_cases other : x = y
  · exact other
  have large := gap x y h other
  have small := bounded x y
  omega
-- END_PROOF:unique

-- Row weights can be common-denominator numerators. Observing
-- success or failure is a partition of the same forecast mass.
theorem conserved (p hit miss step total : Nat) (partition : hit+miss = total) :
    p*hit*step+p*miss*step = p*total*step := by
-- BEGIN_PROOF:conserved
  rw [← Nat.add_mul, ← Nat.mul_add, partition]
-- END_PROOF:conserved

-- For one committed experiment, optimize the two continuations
-- separately on joint masses. Keeping one fixed cannot do better.
theorem policy {A : Type} (hit miss : A → Nat) (a b : A)
    (high : ∀ x, hit x ≤ hit a) (low : ∀ x, miss x ≤ miss b) (fixed : A) :
    hit fixed + miss fixed ≤ hit a + miss b := by
-- BEGIN_PROOF:policy
  exact Nat.add_le_add (high fixed) (low fixed)
-- END_PROOF:policy

-- A redraw gives the same next-state values on either branch.
theorem redraw {A : Type} (scores : A → Nat) (winner : A)
    (best : ∀ x, scores x ≤ scores winner) (x y : A) (hit miss : Nat) :
    hit*scores x + miss*scores y ≤ (hit+miss)*scores winner := by
-- BEGIN_PROOF:redraw
  rw [Nat.add_mul]
  exact Nat.add_le_add (Nat.mul_le_mul_left _ (best x)) (Nat.mul_le_mul_left _ (best y))
-- END_PROOF:redraw

#print axioms unique
#print axioms conserved
#print axioms policy
#print axioms redraw
end Inference
