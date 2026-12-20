/-
FRAME: bridge
CONSTRUCTION INPUTS: anonymous bit rows and responses, available calibration states and target pairs after learning
VERIFICATION INPUTS: hidden generators, complete response tables, alternate completions and target outcomes
CARRIER: catalytic_tape
REPRO: python -B run79.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer predictive relations and design a follow-up probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
-/
import Std
set_option autoImplicit false
namespace Witness79
variable {X C : Type}

theorem exact_support (f : X → Bool) (agree : C → X → X → Prop) (s : C) :
    (∀ x y, agree s x y → f x = f y) ↔
    (∀ x y, f x ≠ f y → ¬ agree s x y) := by
-- BEGIN_PROOF:exact_support
  constructor
  · intro keep x y diff same
    exact diff (keep x y same)
  · intro hit x y same
    apply Classical.byContradiction
    intro diff
    exact hit x y diff same
-- END_PROOF:exact_support

theorem unseen (train : X → Prop) (x : X) (hx : ¬ train x) (f : X → Bool) :
    ∃ g : X → Bool, (∀ t, train t → f t = g t) ∧ f x ≠ g x := by
-- BEGIN_PROOF:unseen
  classical
  refine ⟨fun t => if train t then f t else !(f t), ?_, ?_⟩
  · intro t ht
    simp [ht]
  · simp [hx]
-- END_PROOF:unseen
#print axioms exact_support
#print axioms unseen
end Witness79
