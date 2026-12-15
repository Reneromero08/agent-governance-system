/-
FRAME: bridge
CONSTRUCTION INPUTS: inherited sensor and opening, synthetic signs and erasures, current paid evidence
VERIFICATION INPUTS: fresh solver schedules, target signs and competing buyers
CARRIER: catalytic_tape
REPRO: python -B run58.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an experiment to question the coordinate system itself
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded signed returns on finite balanced rows
-/
import Std
set_option autoImplicit false
namespace Pivot58

-- Given signs true, false at 0, 1, these are the complete possible
-- triples on dates 2, 5, 6 for plain periods 3 and 4 respectively.
-- The fourth entry in the period-4 word is never requested.
def three (a : Bool) : Bool × Bool × Bool := (a, a, true)
def four (b : Bool) : Bool × Bool × Bool := (b, false, b)
def ab (x : Bool × Bool × Bool) := (x.1, x.2.1)
def ac (x : Bool × Bool × Bool) := (x.1, x.2.2)
def bc (x : Bool × Bool × Bool) := x.2
def response (x : Bool × Bool × Bool) :=
  if x.1 then x.2.1 else x.2.2

theorem overlap :
    (∃ a b, ab (three a) = ab (four b)) ∧
    (∃ a b, ac (three a) = ac (four b)) ∧
    (∃ a b, bc (three a) = bc (four b)) := by
-- BEGIN_PROOF:overlap
  exact ⟨⟨false, false, rfl⟩, ⟨true, true, rfl⟩, ⟨false, true, rfl⟩⟩
-- END_PROOF:overlap

theorem disjoint (a b : Bool) : three a ≠ four b := by
-- BEGIN_PROOF:disjoint
  cases a <;> cases b <;> decide
-- END_PROOF:disjoint

theorem pivot (a b : Bool) :
    response (three a) = true ∧ response (four b) = false := by
-- BEGIN_PROOF:pivot
  cases a <;> cases b <;> exact ⟨rfl, rfl⟩
-- END_PROOF:pivot

-- Any common completion of the two clocks must be constant on each
-- tested equality edge after sign normalization.
inductive Path (edge : Nat → Nat → Prop) : Nat → Nat → Prop
  | single {a b} : edge a b → Path edge a b
  | join {a b c} : Path edge a b → Path edge b c → Path edge a c

theorem separates (edge : Nat → Nat → Prop) (s : Nat → Bool) (a b : Nat)
    (route : Path edge a b) (opposite : s a ≠ s b) :
    ¬ (∀ i j, edge i j → s i = s j) := by
-- BEGIN_PROOF:separates
  intro consistent
  apply opposite
  clear opposite
  induction route with
  | single e => exact consistent _ _ e
  | join _ _ ih₁ ih₂ => exact ih₁.trans ih₂
-- END_PROOF:separates

#print axioms overlap
#print axioms disjoint
#print axioms pivot
#print axioms separates
end Pivot58
