/-
FRAME: readout
OFF-FRAME: simulated sample exchange with real quantized image operations
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B interlock_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, causal order of discoveries in coupled processes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
-/
import Std
set_option autoImplicit false

namespace Interlock
variable {I X : Type}

inductive Reach (S : X → Prop) (f : I → X → X → X)
    (ok : I → X → X → Prop) : X → Prop where
  | base (x) : S x → Reach S f ok x
  | step (i x y) : Reach S f ok x → Reach S f ok y → ok i x y →
      Reach S f ok (f i x y)

-- ok allows precisely calls that keep an earlier station ambiguous.
-- diff marks pairs separating the two laws at a distinct target.
theorem certificate (S : X → Prop) (f : I → X → X → X)
    (ok : I → X → X → Prop) (diff : X → X → Prop) :
    (∀ x y, Reach S f ok x → Reach S f ok y → ¬ diff x y) ↔
    ∃ C : X → Prop, (∀ x, S x → C x) ∧
      (∀ i x y, C x → C y → ok i x y → C (f i x y)) ∧
      (∀ x y, C x → C y → ¬ diff x y) := by
-- BEGIN_PROOF:certificate
  constructor
  · intro blocked
    exact ⟨Reach S f ok, Reach.base, Reach.step, blocked⟩
  · rintro ⟨C, base, step, blocked⟩ x y hx hy
    have inside : ∀ z, Reach S f ok z → C z := by
      intro z h
      induction h with
      | base a ha => exact base a ha
      | step i a b _ _ allowed ih jh => exact step i a b ih jh allowed
    exact blocked x y (inside x hx) (inside y hy)
-- END_PROOF:certificate
end Interlock
#print axioms Interlock.certificate
