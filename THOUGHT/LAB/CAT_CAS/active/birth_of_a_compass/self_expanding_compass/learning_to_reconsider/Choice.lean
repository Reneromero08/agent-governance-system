/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B choices.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, measure the memory needed for the next experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite B4 plans with a final probe menu
-/
import Std
set_option autoImplicit false
namespace Choice
variable {S A M : Type}

-- Two opposite strict preferences on the same menu prohibit sharing a code.
theorem conflict (wins : S → A → Prop) (code : S → M)
    (pickLeft : M → A → A → Bool)
    (optimal : ∀ s x y, (wins s x ∨ wins s y) →
      wins s (if pickLeft (code s) x y then x else y))
    (s t : S) (x y : A)
    (sx : wins s x) (sy : ¬ wins s y) (tx : ¬ wins t x) (ty : wins t y) :
    code s ≠ code t := by
-- BEGIN_PROOF:conflict
  intro eq
  have p := optimal s x y (Or.inl sx)
  have q := optimal t x y (Or.inr ty)
  rw [eq] at p
  cases h : pickLeft (code t) x y
  · simp [h] at p
    exact sy p
  · simp [h] at q
    exact tx q
-- END_PROOF:conflict

-- An earlier rank wins whenever any later menu entry wins.
theorem choose (wins : A → Prop) (menu : A → Prop) (rank : A → Nat)
    (order : ∀ x y, rank x ≤ rank y → wins y → wins x)
    (x : A) (best : ∀ y, menu y → rank x ≤ rank y)
    (possible : ∃ y, menu y ∧ wins y) : wins x := by
-- BEGIN_PROOF:choose
  obtain ⟨y, offered, good⟩ := possible
  exact order x y (best y offered) good
-- END_PROOF:choose

#print axioms conflict
#print axioms choose
end Choice
