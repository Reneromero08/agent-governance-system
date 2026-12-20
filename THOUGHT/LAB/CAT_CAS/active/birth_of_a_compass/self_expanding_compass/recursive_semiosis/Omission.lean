/-
FRAME: bridge
CONSTRUCTION INPUTS: anonymous bit rows and responses, available calibration states and target pairs after learning
VERIFICATION INPUTS: hidden generators, complete response tables, alternate completions and target outcomes
CARRIER: catalytic_tape
REPRO: python -B run80.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, challenge exclusions and locate counterexamples
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
-/
import Std
set_option autoImplicit false
namespace Omission80

theorem necessary {I : Type} (support : I → Prop) (i : I)
    (a b : I → Bool) (same : ∀ j, j ≠ i → a j = b j)
    (y z : Bool) (opposite : y ≠ z)
    (fit : (∀ j, support j → a j = b j) → y = z) : support i := by
-- BEGIN_PROOF:necessary
  apply Classical.byContradiction
  intro omitted
  apply opposite
  apply fit
  intro j hj
  exact same j (fun h => omitted (h ▸ hj))
-- END_PROOF:necessary

theorem shrink (n k : Nat) (a b c : Bool) (opposite : a ≠ b)
    (bound : n ≤ 2 * k) :
    (a ≠ c ∧ n / 2 ≤ k) ∨ (c ≠ b ∧ n - n / 2 ≤ k) := by
-- BEGIN_PROOF:shrink
  by_cases h : a = c
  · right
    exact ⟨h ▸ opposite, by omega⟩
  · left
    exact ⟨h, by omega⟩
-- END_PROOF:shrink
#print axioms necessary
#print axioms shrink
end Omission80
