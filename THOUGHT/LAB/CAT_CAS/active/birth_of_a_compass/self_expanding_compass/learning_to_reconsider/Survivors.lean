/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B survivors.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, characterize the memory of unresolved sign changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: uniform signed frames and fixed conjugation lists
-/
import Std
set_option autoImplicit false
namespace Survivors
variable {G A : Type}

-- For each unresolved symmetry, ok lists the probes it survives.
def remains (ok : G → A → Prop) (bad : G → Prop) (plan : A → Prop) : Prop :=
  ∃ g, bad g ∧ ∀ a, plan a → ok g a

-- After a probe, keep only still-compatible symmetries.
theorem step (ok : G → A → Prop) (bad : G → Prop) (a : A) (plan : A → Prop) :
    remains ok (fun g => bad g ∧ ok g a) plan ↔
    remains ok bad (fun b => b = a ∨ plan b) := by
-- BEGIN_PROOF:step
  constructor
  · rintro ⟨g, ⟨old, first⟩, later⟩
    refine ⟨g, old, ?_⟩
    intro b h
    rcases h with h | h
    · exact h.symm ▸ first
    · exact later b h
  · rintro ⟨g, old, all⟩
    exact ⟨g, ⟨old, all a (Or.inl rfl)⟩, fun b h => all b (Or.inr h)⟩
-- END_PROOF:step

-- All future failures of L are failures of R exactly when every
-- witness on the left is dominated by a witness on the right.
theorem dominance (ok : G → A → Prop) (L R : G → Prop) :
    (∀ p, remains ok L p → remains ok R p) ↔
    (∀ g, L g → ∃ h, R h ∧ ∀ a, ok g a → ok h a) := by
-- BEGIN_PROOF:dominance
  constructor
  · intro transfer g live
    exact transfer (ok g) ⟨g, live, fun _ x => x⟩
  · rintro dom p ⟨g, live, fits⟩
    obtain ⟨h, good, bigger⟩ := dom g live
    exact ⟨h, good, fun a obs => bigger a (fits a obs)⟩
-- END_PROOF:dominance

#print axioms step
#print axioms dominance
end Survivors
