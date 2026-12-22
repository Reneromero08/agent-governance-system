/-
FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_coframe.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, compiling signed observations into new experiments and predicting unseen compositions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Coframe

def rel {S : Type} (f g : S → Bool) (s : Bool) : Prop :=
  ∀ x, f x = (g x ^^ s)

theorem stable {S : Type} (f g : S → Bool) (s : Bool) (a : S → S)
    (e : rel f g s) : rel (f ∘ a) (g ∘ a) s := by
-- BEGIN_PROOF:stable
  intro x
  exact e (a x)
-- END_PROOF:stable

theorem compose {S : Type} (f g h : S → Bool) (s t : Bool)
    (e : rel f g s) (d : rel g h t) : rel f h (t ^^ s) := by
-- BEGIN_PROOF:compose
  intro x
  rw [e x, d x]
  cases h x <;> cases t <;> cases s <;> decide
-- END_PROOF:compose

theorem reverse {S : Type} (f g : S → Bool) (s : Bool) (a : S → S)
    (inv : ∀ x, a (a x) = x) (e : rel (f ∘ a) g s) : rel (g ∘ a) f s := by
-- BEGIN_PROOF:reverse
  intro x
  have hx := e (a x)
  simp only [Function.comp_apply, inv] at hx
  change g (a x) = (f x ^^ s)
  rw [hx]
  cases g (a x) <;> cases s <;> decide
-- END_PROOF:reverse
end Coframe
#print axioms Coframe.stable
#print axioms Coframe.compose
#print axioms Coframe.reverse
