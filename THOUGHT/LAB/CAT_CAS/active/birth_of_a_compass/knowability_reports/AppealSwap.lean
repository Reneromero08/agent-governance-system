/-
FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_appeal.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revising the value of a measurement from later decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
-/
import Std
set_option autoImplicit false
namespace AppealSwap

def solves {W Q : Type} (answer : W → Q → Bool) (asked : Q → Prop) (i : W) :=
  ∀ j, (∀ q, asked q → answer i q = answer j q) → i = j

theorem exchange {W Q : Type} (answer : W → Q → Bool) (asked : Q → Prop)
    (i : W) (k r : Q) :
    solves answer (fun q => (asked q ∧ q ≠ k) ∨ q = r) i ↔
    ∀ j, i ≠ j → (∀ q, asked q → q ≠ k → answer i q = answer j q) →
      answer i r ≠ answer j r := by
-- BEGIN_PROOF:exchange
  constructor
  · intro h j ne rest same
    apply ne
    apply h
    intro q hq
    rcases hq with ⟨seen, diff⟩ | eq
    · exact rest q seen diff
    · subst q
      exact same
  · intro h j agrees
    apply Classical.byContradiction
    intro ne
    exact h j ne (fun q seen diff => agrees q (.inl ⟨seen, diff⟩))
      (agrees r (.inr rfl))
-- END_PROOF:exchange

end AppealSwap
#print axioms AppealSwap.exchange
