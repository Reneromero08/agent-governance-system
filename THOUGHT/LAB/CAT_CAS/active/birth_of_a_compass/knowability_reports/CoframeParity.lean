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
namespace CoframeParity

def tag {E : Type} (label : E → Bool) : List E → Bool
  | [] => false
  | e :: tail => label e ^^ tag label tail

theorem perturb {E : Type} (s mask : E → Bool) (w : List E) :
    tag (fun e => s e ^^ mask e) w = (tag s w ^^ tag mask w) := by
-- BEGIN_PROOF:perturb
  induction w with
  | nil => rfl
  | cons e t ih =>
    rw [tag, ih, tag, tag]
    cases s e <;> cases mask e <;> cases tag s t <;> cases tag mask t <;> decide
-- END_PROOF:perturb

theorem hidden {E : Type} (s mask : E → Bool) (seen : List E → Prop)
    (w : List E) (silent : ∀ u, seen u → tag mask u = false)
    (odd : tag mask w = true) :
    (∀ u, seen u → tag (fun e => s e ^^ mask e) u = tag s u) ∧
    tag (fun e => s e ^^ mask e) w ≠ tag s w := by
-- BEGIN_PROOF:hidden
  constructor
  · intro u hu
    rw [perturb, silent u hu]
    cases tag s u <;> decide
  · rw [perturb, odd]
    cases tag s w <;> decide
-- END_PROOF:hidden
end CoframeParity
#print axioms CoframeParity.perturb
#print axioms CoframeParity.hidden
