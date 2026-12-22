/-
FRAME: readout
OFF-FRAME: sparse changes to a public broadcast on anonymous Lab trees
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B willow_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, inducing a communication program by testing its effect on identity transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
-/
import Std
set_option autoImplicit false

namespace Willow

-- Within a fixed first-bit group, count copies still having an all-zero
-- tail. Every subsequent application can pulse at most one such copy.
theorem surviving (pop : Nat → Nat) (loss : ∀ t, pop t ≤ pop (t+1) + 1)
    (t : Nat) : pop 0 ≤ pop t + t := by
-- BEGIN_PROOF:surviving
  induction t with
  | zero => omega
  | succ n ih =>
    have h := loss n
    omega
-- END_PROOF:surviving

def tied (n : Nat) : Nat := if n ≤ 1 then 0 else n

-- If there are too many copies, at most one outstanding first-bit
-- group can contribute a unique unpulsed item.
theorem ceiling (a b x y t : Nat)
    (first : a ≤ x+t) (second : b ≤ y+t)
    (overflow : 2*(1+t) < a+b) :
    a+b ≤ tied x + tied y + 2*t + 1 := by
-- BEGIN_PROOF:ceiling
  unfold tied
  split <;> split <;> omega
-- END_PROOF:ceiling

theorem capacity (a b x y t : Nat)
    (first : a ≤ x+t) (second : b ≤ y+t)
    (distinct : tied x + tied y = 0) :
    a+b ≤ 2*(1+t) := by
-- BEGIN_PROOF:capacity
  unfold tied at distinct
  split at distinct <;> split at distinct <;> omega
-- END_PROOF:capacity

-- The threshold itself is feasible for this abstract count argument.
theorem boundary (t : Nat) : tied ((t+1)-t) + tied ((t+1)-t) = 0 := by
-- BEGIN_PROOF:boundary
  simp [tied]
-- END_PROOF:boundary

#print axioms surviving
#print axioms ceiling
#print axioms capacity
#print axioms boundary
end Willow
