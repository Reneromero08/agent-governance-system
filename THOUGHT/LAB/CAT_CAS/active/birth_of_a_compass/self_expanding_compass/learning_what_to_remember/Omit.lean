/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_spare.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to spend a short remaining query budget
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded residual inquiries in the noiseless overlap game
-/
import Std
set_option autoImplicit false
namespace Omit

variable {I : Type} [DecidableEq I]

def positive (active group : I → Prop) : Prop :=
  ∃ i, active i ∧ group i

theorem one (active group : I → Prop) (x : I)
    (live : positive active group)
    (rest : ¬ positive active (fun i => group i ∧ i ≠ x)) :
    ∀ i, active i ∧ group i ↔ i = x := by
-- BEGIN_PROOF:one
  have only : ∀ i, active i ∧ group i → i = x := by
    intro i hi
    exact if h : i = x then h else False.elim (rest ⟨i, hi.1, hi.2, h⟩)
  intro i
  constructor
  · exact only i
  · intro e
    obtain ⟨j,hj,gj⟩ := live
    have h : i = j := e.trans (only j ⟨hj,gj⟩).symm
    rw [h]
    exact ⟨hj,gj⟩
-- END_PROOF:one

theorem several (active group : I → Prop) (x a b : I)
    (ha : active a ∧ group a) (hb : active b ∧ group b) (different : a ≠ b) :
    positive active (fun i => group i ∧ i ≠ x) := by
-- BEGIN_PROOF:several
  exact if h : a = x then ⟨b,hb.1,hb.2,fun e => different (h.trans e.symm)⟩
        else ⟨a,ha.1,ha.2,h⟩
-- END_PROOF:several

#print axioms one
#print axioms several
end Omit
