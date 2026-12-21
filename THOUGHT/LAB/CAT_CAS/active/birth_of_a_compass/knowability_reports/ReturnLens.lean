/-
FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_return_lens.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning to change the measured loop when motion preserves a blind spot
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
-/
import Std
set_option autoImplicit false
namespace ReturnLens

def repeatStep {S : Type} (f : S → S) (x : S) : Nat → S
  | 0 => x
  | k+1 => f (repeatStep f x k)

theorem carry {S : Type} (a b : S → S) (x : S) (k : Nat) :
    repeatStep (a ∘ b) (a x) k = a (repeatStep (b ∘ a) x k) := by
-- BEGIN_PROOF:carry
  induction k with
  | zero => rfl
  | succ n ih =>
    rw [repeatStep, ih, repeatStep]
    rfl
-- END_PROOF:carry

theorem sameReturn {S : Type} (a b : S → S) (x : S) (k : Nat)
    (inj : ∀ s t, a s = a t → s = t) :
    repeatStep (a ∘ b) (a x) k = a x ↔ repeatStep (b ∘ a) x k = x := by
-- BEGIN_PROOF:sameReturn
  rw [carry]
  exact ⟨inj _ _, congrArg a⟩
-- END_PROOF:sameReturn

end ReturnLens
#print axioms ReturnLens.carry
#print axioms ReturnLens.sameReturn
