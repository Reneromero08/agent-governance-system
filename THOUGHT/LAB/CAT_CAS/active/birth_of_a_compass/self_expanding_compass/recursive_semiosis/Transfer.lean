/-
FRAME: bridge
CONSTRUCTION INPUTS: visible source rows, source action and feedback, then fresh state and changed goal, supplied law prior
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run84.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer one failed intervention across states and roles
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
-/
import Std
set_option autoImplicit false
namespace Transfer84

def Best {I : Type} (f : I → Nat) (i : I) := ∀ j, f j ≤ f i

theorem preserve {I : Type} (f : I → Nat) (i : I) (c : Nat) (hc : 0 < c) :
    Best (fun j => c * f j) i ↔ Best f i := by
-- BEGIN_PROOF:preserve
  constructor
  · intro h j
    exact Nat.le_of_mul_le_mul_left (h j) hc
  · intro h j
    exact Nat.mul_le_mul_left c (h j)
-- END_PROOF:preserve

-- A common maximizer stays optimal under any nonnegative mixture.
theorem mixture {I : Type} (f g : I → Nat) (i : I) (a b : Nat)
    (hf : Best f i) (hg : Best g i) : Best (fun j => a*f j + b*g j) i := by
-- BEGIN_PROOF:mixture
  intro j
  exact Nat.add_le_add (Nat.mul_le_mul_left a (hf j)) (Nat.mul_le_mul_left b (hg j))
-- END_PROOF:mixture
#print axioms preserve
#print axioms mixture
end Transfer84
