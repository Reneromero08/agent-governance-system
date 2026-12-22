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
namespace Appeal

def fits {W Q : Type} (reply : W → Q → Bool) (used : Q → Prop)
    (i j : W) : Prop := ∀ q, used q → reply i q = reply j q

theorem critical {W Q : Type} (reply : W → Q → Bool) (used : Q → Prop)
    (i : W) (k : Q) (solved : ∀ j, fits reply used i j → i = j) :
    (∃ j, i ≠ j ∧ fits reply (fun q => used q ∧ q ≠ k) i j) ↔
    (∃ j, used k ∧ reply i k ≠ reply j k ∧
      fits reply (fun q => used q ∧ q ≠ k) i j) := by
-- BEGIN_PROOF:critical
  constructor
  · rintro ⟨j, ne, rest⟩
    have hk : used k := by
      apply Classical.byContradiction
      intro h
      apply ne
      apply solved
      intro q hq
      exact rest q ⟨hq, fun e => h (e ▸ hq)⟩
    refine ⟨j, hk, ?_, rest⟩
    intro same
    apply ne
    apply solved
    intro q hq
    by_cases e : q = k
    · subst q
      exact same
    · exact rest q ⟨hq, e⟩
  · rintro ⟨j, _, diff, rest⟩
    exact ⟨j, fun e => diff (congrArg (fun x => reply x k) e), rest⟩
-- END_PROOF:critical

end Appeal
#print axioms Appeal.critical
