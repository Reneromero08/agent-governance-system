/-
FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, anonymous row families, verified branch costs, public probes and previous openings
VERIFICATION INPUTS: new error channels, fixed references, all single faults, novel solutions, matched budgets and rollback
CARRIER: catalytic_tape
REPRO: python -B run68.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reuse equivalent branches and learn how to leave a solved pair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
-/
import Std
set_option autoImplicit false
namespace Capacity68

def singles : List Nat → Nat
  | [] => 0
  | x :: xs => (if x = 1 then 1 else 0) + singles xs

-- In the signed residue channel a displacement can erase a hit on
-- either reading. Zero residue needs no displacement.
theorem erase (h q r : Int) :
    h * ((q + -q) - 0) = 0 ∧ h * (0 - (r + -r)) = 0 := by
-- BEGIN_PROOF:erase
  have hq : q + -q = 0 := by omega
  have hr : r + -r = 0 := by omega
  simp [hq, hr]
-- END_PROOF:erase

-- Any earlier prefix with fewer than two hits per word on average
-- still admits a word with at most one hit.
theorem survives (xs : List Nat) (small : xs.sum < 2 * xs.length) :
    ∃ x ∈ xs, x ≤ 1 := by
-- BEGIN_PROOF:survives
  induction xs with
  | nil => simp at small
  | cons x xs ih =>
    by_cases h : x ≤ 1
    · exact ⟨x, by simp, h⟩
    · simp only [List.sum_cons, List.length_cons] at small
      obtain ⟨y, hy, hy'⟩ := ih (by omega)
      exact ⟨y, by simp [hy], hy'⟩
-- END_PROOF:survives

theorem countHits (xs : List Nat) (touched : 0 ∉ xs) :
    2 * xs.length ≤ xs.sum + singles xs := by
-- BEGIN_PROOF:countHits
  induction xs with
  | nil => simp [singles]
  | cons x xs ih =>
    have hx : x ≠ 0 := fun h => touched (by simp [h])
    have hist := ih (fun h => touched (by simp [h]))
    simp only [List.sum_cons, List.length_cons, singles]
    split <;> omega
-- END_PROOF:countHits

-- Conditional on the physical incidence bound, no untouched word
-- and sufficient reply slots for both signs of every singleton.
theorem necessary (d : Nat) (xs : List Nat) (load : xs.sum ≤ 3 * d)
    (touched : 0 ∉ xs) (slots : 2 * singles xs ≤ 4) :
    2 * xs.length ≤ 3 * d + 2 := by
-- BEGIN_PROOF:necessary
  have h := countHits xs touched
  omega
-- END_PROOF:necessary

theorem fifteen (xs : List Nat) (m : xs.length = 15) (d : Nat) (short : d ≤ 9)
    (load : xs.sum ≤ 3 * d) : 0 ∈ xs ∨ 6 ≤ 2 * singles xs := by
-- BEGIN_PROOF:fifteen
  by_cases h : 0 ∈ xs
  · exact Or.inl h
  · have h' := countHits xs h
    exact Or.inr (by omega)
-- END_PROOF:fifteen

#print axioms erase
#print axioms survives
#print axioms countHits
#print axioms necessary
#print axioms fifteen
end Capacity68
