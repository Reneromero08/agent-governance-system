/-
FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, paired modular readings, public triples and anonymous planner scores
VERIFICATION INPUTS: fresh fixed references, every physical fault, matched training, search costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run67.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate feasible failures and learn to search the same space better
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
-/
import Std
set_option autoImplicit false
namespace Descent67

-- Any non-return must beat the incoming edge under the same symmetric
-- natural-valued score. This is a condition, not an axiom about search.
theorem turn {A : Type} (E : A → A → Nat) (w : Nat → A)
    (sym : ∀ x y, E x y = E y x)
    (improve : ∀ i, w (i+2) ≠ w i →
      E (w (i+1)) (w (i+2)) < E (w (i+1)) (w i)) :
    ∃ i, i ≤ E (w 0) (w 1) ∧ w (i+2) = w i := by
-- BEGIN_PROOF:turn
  classical
  apply Classical.byContradiction
  intro none
  have bound : ∀ i : Nat, E (w i) (w (i+1)) + i ≤ E (w 0) (w 1) := by
    intro i
    induction i with
    | zero => simp
    | succ i ih =>
      have away : w (i+2) ≠ w i := fun h => none ⟨i, by omega, h⟩
      have step := improve i away
      rw [sym (w (i+1)) (w i)] at step
      change E (w (i+1)) (w (i+2)) + (i+1) ≤ E (w 0) (w 1)
      omega
  have h := bound (E (w 0) (w 1) + 1)
  omega
-- END_PROOF:turn

theorem repeat_pair {A : Type} (w : Nat → A) (next : A → A)
    (stable : ∀ j, w (j+1) = next (w j)) (i : Nat) (h : w (i+2) = w i) :
    ∀ k : Nat, w (i+k+2) = w (i+k) := by
-- BEGIN_PROOF:repeat
  intro k
  induction k with
  | zero => exact h
  | succ k ih =>
    change w (i+k+2+1) = w (i+k+1)
    rw [stable (i+k+2), stable (i+k), ih]
-- END_PROOF:repeat

#print axioms turn
#print axioms repeat_pair
end Descent67
