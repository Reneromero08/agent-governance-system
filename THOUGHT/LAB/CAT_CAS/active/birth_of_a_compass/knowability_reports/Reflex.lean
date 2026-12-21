/-
FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_reflex.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recursive falsification and reuse with online Eigen updates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Reflex

def addTest {S : Type} (R : S → S → Prop) (f : S → Bool) (x y : S) : Prop :=
  R x y ∧ f x = f y

theorem refine {S : Type} (R : S → S → Prop) (f : S → Bool) (x y : S)
    (old : R x y) (split : f x ≠ f y) :
    (R x y ∧ ¬addTest R f x y) ∧
    ∀ a b, ¬R a b → ¬addTest R f a b := by
-- BEGIN_PROOF:refine
  exact ⟨⟨old, fun h => split h.2⟩, fun _ _ denied h => denied h.1⟩
-- END_PROOF:refine

def run {S A : Type} (step : A → S → S) (s : S) (w : List A) : S :=
  w.foldl (fun x a => step a x) s

theorem closure {S A : Type} (step : A → S → S) (R : S → S → Prop)
    (lamp : S → Bool) (observe : ∀ s t, R s t → lamp s = lamp t)
    (stable : ∀ a s t, R s t → R (step a s) (step a t))
    (w : List A) (x y : S) (tie : R x y) :
    lamp (run step x w) = lamp (run step y w) := by
-- BEGIN_PROOF:closure
  induction w generalizing x y with
  | nil => exact observe x y tie
  | cons a rest ih => exact ih (step a x) (step a y) (stable a x y tie)
-- END_PROOF:closure

end Reflex
#print axioms Reflex.refine
#print axioms Reflex.closure
