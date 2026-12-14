/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_decoder.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise the rule for accepting evidence from inherited preparations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite symbolic meters and reversible relays
-/
import Std
set_option autoImplicit false
namespace Decision
variable {E S T : Type}

-- Events include every allowed realization of every calibration fixture.
def safe (signal : E → S) (need : E → T) : Prop :=
  ∀ a b, signal a = signal b → need a = need b

theorem necessary (f : E → S) (g : E → T) (d : S → T)
    (correct : ∀ a, d (f a) = g a) : safe f g := by
-- BEGIN_PROOF:necessary
  intro a b h
  rw [← correct a, ← correct b, h]
-- END_PROOF:necessary

theorem sufficient (f : E → S) (g : E → T) (fallback : T)
    (ok : safe f g) : ∃ d : S → T, ∀ a, d (f a) = g a := by
-- BEGIN_PROOF:sufficient
  classical
  refine ⟨fun s => if h : ∃ b, f b = s then g h.choose else fallback, ?_⟩
  intro a
  have witness : ∃ b, f b = f a := ⟨a, rfl⟩
  simp only [dite_eq_left witness]
  exact ok _ _ witness.choose_spec
-- END_PROOF:sufficient

theorem reuse {U : Type} (f : E → S) (g : E → T) (h : E → U)
    (a : safe f g) (b : safe g h) : safe f h := by
-- BEGIN_PROOF:reuse
  exact fun x y eq => b x y (a x y eq)
-- END_PROOF:reuse

#print axioms necessary
#print axioms sufficient
#print axioms reuse
end Decision
