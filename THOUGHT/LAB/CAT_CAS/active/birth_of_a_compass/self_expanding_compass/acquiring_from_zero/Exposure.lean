/-
FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run48.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a buyer from uncertainty before any warmup
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
-/
import Std
set_option autoImplicit false
namespace Exposure

-- Counts of offers of a minus and a plus after removing the phase.
abbrev Counts := Nat × Nat

def pay : List Counts → List Bool → Nat
  | [], _ => 0
  | (a,_) :: rest, [] => a + pay rest []
  | (a,b) :: rest, x :: more => (if x then b else a) + pay rest more

def witness : List Counts → List Bool
  | [] => []
  | (a,b) :: rest => decide (b < a) :: witness rest

def floorCost : List Counts → Nat
  | [] => 0
  | (a,b) :: rest => min a b + floorCost rest

theorem lower (xs : List Counts) (v : List Bool) :
    floorCost xs ≤ pay xs v := by
-- BEGIN_PROOF:lower
  induction xs generalizing v with
  | nil => exact Nat.le_refl 0
  | cons pair rest ih =>
    obtain ⟨a,b⟩ := pair
    cases v with
    | nil => exact Nat.add_le_add (Nat.min_le_left a b) (ih [])
    | cons x more =>
      cases x
      · exact Nat.add_le_add (Nat.min_le_left a b) (ih more)
      · exact Nat.add_le_add (Nat.min_le_right a b) (ih more)
-- END_PROOF:lower

theorem exactCost (xs : List Counts) :
    pay xs (witness xs) = floorCost xs := by
-- BEGIN_PROOF:exactCost
  induction xs with
  | nil => rfl
  | cons pair rest ih =>
    obtain ⟨a,b⟩ := pair
    simp only [pay, witness, floorCost, ih, decide_eq_true_eq]
    split <;> omega
-- END_PROOF:exactCost

theorem complete (xs : List Counts) :
    (witness xs).length = xs.length := by
-- BEGIN_PROOF:complete
  induction xs with
  | nil => rfl
  | cons pair rest ih =>
    obtain ⟨a,b⟩ := pair
    simp [witness, ih]
-- END_PROOF:complete

theorem guaranteed (xs : List Counts) (n : Nat) :
    n ≤ floorCost xs ↔ ∀ v, v.length = xs.length → n ≤ pay xs v := by
-- BEGIN_PROOF:guaranteed
  constructor
  · intro h v _
    exact Nat.le_trans h (lower xs v)
  · intro h
    rw [← exactCost xs]
    exact h (witness xs) (complete xs)
-- END_PROOF:guaranteed

set_option maxRecDepth 2048 in
theorem circuit : ∀ i : Fin 256,
    Bool.xor (Bool.xor ((i.val &&& 1) == 1) ((i.val &&& 80) == 80))
      ((i.val &&& 128) == 128) =
    Bool.xor (Bool.xor (i.val.testBit 0)
      (i.val.testBit 4 && i.val.testBit 6)) (i.val.testBit 7) := by
-- BEGIN_PROOF:circuit
  decide
-- END_PROOF:circuit

end Exposure
#print axioms Exposure.lower
#print axioms Exposure.exactCost
#print axioms Exposure.complete
#print axioms Exposure.guaranteed
#print axioms Exposure.circuit
