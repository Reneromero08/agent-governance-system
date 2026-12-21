/-
FRAME: readout
OFF-FRAME: reconstruction diagnostic on anonymous parser configurations
CARRIER: catalytic_tape
REPRO: python3 -B audit_spindle.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing learning which experiments to compose
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Spindle

-- If the responses transform together, a successful measurement transports.
theorem transport {S W O : Type} (observe : S → W → O)
    (mate : S → S) (edit : W → W) (render : O → O)
    (injective : ∀ a b, render a = render b → a = b)
    (commute : ∀ s w, observe (mate s) (edit w) = render (observe s w))
    (a b : S) (w : W) (diff : observe a w ≠ observe b w) :
    observe (mate a) (edit w) ≠ observe (mate b) (edit w) := by
-- BEGIN_PROOF:transport
  intro eq
  rw [commute, commute] at eq
  exact diff (injective _ _ eq)
-- END_PROOF:transport

-- A preprocessing option fixing all emitted letters has no observable effect,
-- including when expansion depends on the current column.
theorem invisible {A B O : Type} (expand : List A → List B)
    (option : B → B) (downstream : List B → O)
    (fixed : ∀ w, ∀ x ∈ expand w, option x = x) (w : List A) :
    downstream ((expand w).map option) = downstream (expand w) := by
-- BEGIN_PROOF:invisible
  have aux : ∀ xs : List B, (∀ x ∈ xs, option x = x) → xs.map option = xs := by
    intro xs
    induction xs with
    | nil => intro _; rfl
    | cons x xs ih =>
      intro all
      have hd := all x (by simp)
      have tl := ih (fun y hy => all y (by simp [hy]))
      simp [hd, tl]
  exact congrArg downstream (aux _ (fixed w))
-- END_PROOF:invisible

end Spindle
#print axioms Spindle.transport
#print axioms Spindle.invisible
