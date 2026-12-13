/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer active acquisition to independent handoff problems
BRANCH_STATUS: OPEN
OFF_MOONSHOT: published finite private-context tasks without policy tuning
-/
import Std
set_option autoImplicit false

namespace Sender

def conflict (context answer : Nat → Nat) (i j : Nat) : Prop :=
  context i = context j ∧ answer i ≠ answer j

-- For any compatible representative a single decoder output suffices.
theorem color (context answer leaf encode : Nat → Nat)
    (compatible : ∀ i j, conflict context answer i j → encode (leaf i) ≠ encode (leaf j))
    (i j : Nat) (same : context i = context j)
    (message : encode (leaf i) = encode (leaf j)) : answer i = answer j := by
-- BEGIN_PROOF:color
  by_cases h : answer i = answer j
  · exact h
  · exact False.elim (compatible i j ⟨same, h⟩ message)
-- END_PROOF:color

-- Merging two inputs that disagree at a common context is irreversible.
theorem early (answer context leaf : Nat → Nat) (i j : Nat)
    (bad : conflict context answer i j) (same : leaf i = leaf j) :
    ∀ code : Nat → Nat, ¬ ∃ dec : Nat → Nat → Nat,
      ∀ t, dec (code (leaf t)) (context t) = answer t := by
-- BEGIN_PROOF:early
  intro code h
  obtain ⟨dec, ok⟩ := h
  exact bad.2 (by rw [← ok i, ← ok j, same, bad.1])
-- END_PROOF:early

theorem loan : ∀ b m : Bool,
    let disturbed := b ^^ m
    let measured := b ^^ disturbed
    measured = m ∧ (disturbed ^^ m) = b ∧ ((measured ^^ b) ^^ disturbed) = false := by
-- BEGIN_PROOF:loan
  decide
-- END_PROOF:loan

#print axioms color
#print axioms early
#print axioms loan
end Sender
