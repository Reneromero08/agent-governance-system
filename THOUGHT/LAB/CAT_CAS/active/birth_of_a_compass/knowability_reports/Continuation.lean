/-
FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_continuations.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, falsifying partition closure and reusing experimental continuations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Continuation

def closed {X : Type} (obs : X → X → Prop) (q : X → Bool) : Prop :=
  ∀ x y, obs x y → q x = q y

theorem known {X : Type} (obs : X → X → Prop) (p q : X → Bool)
    (s : Bool) (old : closed obs p) (edge : ∀ x, q x = (p x ^^ s)) :
    closed obs q := by
-- BEGIN_PROOF:known
  intro x y h
  rw [edge x, edge y, old x y h]
-- END_PROOF:known

theorem obstruction {X : Type} (obs : X → X → Prop) (q : X → Bool)
    (x y : X) (same : obs x y) (split : q x ≠ q y) : ¬ closed obs q := by
-- BEGIN_PROOF:obstruction
  intro h
  exact split (h x y same)
-- END_PROOF:obstruction
end Continuation
#print axioms Continuation.known
#print axioms Continuation.obstruction
