/-
FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run45.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate reusable memory procedures from the predictions they make
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
-/
import Std
set_option autoImplicit false
namespace Fork

def put (m : Nat → Int) (j : Nat) (x : Int) (i : Nat) :=
  if i = j then x else m i

-- A missing address has two completions consistent with every retained sample.
theorem compatible (m : Nat → Int) (i j : Nat) (x : Int)
    (gap : m j = 0) (seen : m i ≠ 0) :
    put m j x i = m i := by
-- BEGIN_PROOF:compatible
  have h : i ≠ j := by
    intro eq
    exact seen (eq.symm ▸ gap)
  simp [put, h]
-- END_PROOF:compatible

theorem separate (m : Nat → Int) (j : Nat) (phase : Int) (unit : phase ≠ 0) :
    phase * put m j 1 j ≠ phase * put m j (-1) j := by
-- BEGIN_PROOF:separate
  simp [put]
  omega
-- END_PROOF:separate

theorem ambiguity (x y decision : Int) (opposed : x ≠ y) :
    decision ≠ x ∨ decision ≠ y := by
-- BEGIN_PROOF:ambiguity
  by_cases h : decision = x
  · exact Or.inr (h.symm ▸ opposed)
  · exact Or.inl h
-- END_PROOF:ambiguity

theorem undo (x phase : Int) (unit : phase * phase = 1) :
    phase * (phase * x) = x := by
-- BEGIN_PROOF:undo
  rw [← Int.mul_assoc, unit, Int.one_mul]
-- END_PROOF:undo
end Fork
#print axioms Fork.compatible
#print axioms Fork.separate
#print axioms Fork.ambiguity
#print axioms Fork.undo
