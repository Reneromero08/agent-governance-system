/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover what to measure to learn a new decision rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public calibration laws and reversible four-frame software decks
-/
import Std
set_option autoImplicit false

namespace Inquire

-- An unobserved selected bit uniquely completes either parity for
-- every assignment to the other wires. Flipping it swaps the two decks.
theorem unseen (rest target : Bool) :
    ∃ b : Bool, (rest ^^ b) = target ∧ (rest ^^ (!b)) = (!target) ∧
      ∀ c : Bool, (rest ^^ c) = target → c = b := by
-- BEGIN_PROOF:unseen
  exact (by revert rest target; decide)
-- END_PROOF:unseen

def tap (b : Bool) (xs : List Bool) := xs.foldl (fun r x => r ^^ x) b

theorem unwind (b : Bool) (xs : List Bool) :
    tap (tap b xs) xs.reverse = b := by
-- BEGIN_PROOF:unwind
  induction xs generalizing b with
  | nil => rfl
  | cons x xs ih =>
    change tap (tap (b ^^ x) xs) (x :: xs).reverse = b
    rw [List.reverse_cons]
    unfold tap at *
    rw [List.foldl_append, ih]
    cases b <;> cases x <;> rfl
-- END_PROOF:unwind

theorem meter : ∀ b reading : Bool,
    (b ^^ (b ^^ reading)) = reading ∧
      ((reading ^^ b) ^^ (b ^^ reading)) = false := by
-- BEGIN_PROOF:meter
  decide
-- END_PROOF:meter

-- Response conditioning never loses the true state.
theorem retain (states : List Nat) (h : Nat) (obs : Nat → Int)
    (present : h ∈ states) :
    h ∈ states.filter (fun i => obs i == obs h) := by
-- BEGIN_PROOF:retain
  simp [present]
-- END_PROOF:retain

theorem decision (states : List Nat) (truth pick : Nat) (role answer : Nat → Nat)
    (ready : ∀ i ∈ states, ∀ j ∈ states, role i = role j → answer i = answer j)
    (i : truth ∈ states) (j : pick ∈ states) (same : role truth = role pick) :
    answer truth = answer pick := by
-- BEGIN_PROOF:decision
  exact ready truth i pick j same
-- END_PROOF:decision

-- Partition the separated same-context pairs by whether targets differ.
theorem conflicts (xs : List Bool) :
    xs.length - (xs.filter id).length = (xs.filter (fun b => !b)).length := by
-- BEGIN_PROOF:conflicts
  suffices (xs.filter id).length + (xs.filter (fun b => !b)).length = xs.length by omega
  induction xs with
  | nil => rfl
  | cons x tail ih =>
    cases x <;> simp [List.filter] at * <;> omega
-- END_PROOF:conflicts

#print axioms unseen
#print axioms unwind
#print axioms meter
#print axioms retain
#print axioms decision
#print axioms conflicts
end Inquire
