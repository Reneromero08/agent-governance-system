/-
FRAME: readout
OFF-FRAME: blind calibration of text service lengths from byte strings
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B pleat_rank.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, turning successful predictions into experiments against their assumptions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
-/
import Std
set_option autoImplicit false

namespace Pleat
variable {Q P A : Type}

def bill (step : Q → A → Q) (pay : Q → A → Int) (q : Q) : List A → Int
  | [] => 0
  | a :: w => pay q a + bill step pay (step q a) w

-- The actual state reached by each representative has a paid continuation
-- that disagrees with every other one. The states must all be different.
theorem separate (step : Q → A → Q) (pay : Q → A → Int) (reps : P → Q)
    (apart : ∀ i j, i ≠ j → ∃ e, bill step pay (reps i) e ≠ bill step pay (reps j) e)
    (i j : P) (same : reps i = reps j) : i = j := by
-- BEGIN_PROOF:separate
  by_cases h : i = j
  · exact h
  obtain ⟨e, ne⟩ := apart i j h
  exact False.elim (ne (by rw [same]))
-- END_PROOF:separate

-- If all extension prices agree and every other destination is ruled out,
-- a single failure forces an actual extension outside the representatives.
theorem escape (step : Q → A → Q) (pay : Q → A → Int) (reps : P → Q)
    (move : P → A → P) (price : P → A → Int)
    (fees : ∀ i a, pay (reps i) a = price i a)
    (guards : ∀ i a j, j ≠ move i a → ∃ e,
      bill step pay (step (reps i) a) e ≠ bill step pay (reps j) e)
    (start : P) (w : List A)
    (failure : bill step pay (reps start) w ≠ bill move price start w) :
    ∃ i a, ∀ j, step (reps i) a ≠ reps j := by
-- BEGIN_PROOF:escape
  induction w generalizing start with
  | nil => exact False.elim (failure rfl)
  | cons a w ih =>
    by_cases h : step (reps start) a = reps (move start a)
    · apply ih (move start a)
      intro same
      apply failure
      simp only [bill, fees, h, same]
    refine ⟨start, a, ?_⟩
    intro j eq
    by_cases dest : j = move start a
    · exact h (by rw [eq, dest])
    obtain ⟨e, diff⟩ := guards start a j dest
    exact diff (by rw [eq])
-- END_PROOF:escape
#print axioms separate
#print axioms escape
end Pleat
