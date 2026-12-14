/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how long a calibration takes to pay for itself and transfer that estimate to a different budget
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite horizon selection among measured learning procedures
-/
import Std
set_option autoImplicit false

namespace Payoff

-- Predictions use a common positive denominator. Crossing it in
-- integer units is equivalent to earning back the initial deficit.
theorem earned (a b p q d n : Nat) (debt : a ≤ b) (better : q ≤ p) :
    b*d+n*q ≤ a*d+n*p ↔ (b-a)*d ≤ n*(p-q) := by
-- BEGIN_PROOF:earned
  rw [Nat.sub_mul,Nat.mul_sub]
  have hd := Nat.mul_le_mul_right d debt
  have hp := Nat.mul_le_mul_left n better
  omega
-- END_PROOF:earned

theorem keeps (a b p q d n t : Nat)
    (h : b*d + n*q ≤ a*d + n*p) (slope : q ≤ p) :
    b*d + (n+t)*q ≤ a*d + (n+t)*p := by
-- BEGIN_PROOF:keeps
  rw [Nat.add_mul,Nat.add_mul]
  have hm := Nat.mul_le_mul_left t slope
  omega
-- END_PROOF:keeps

-- Applying the same first-order reader to any future suffix
-- leaves an already completed observation history unchanged.
def follow {S A O : Type} (step : S → A) (next : S → O → S) (state : S) : List O → List A
  | [] => []
  | x :: xs => step state :: follow step next (next state x) xs

theorem prior {S A O : Type} (step : S → A) (next : S → O → S) (state : S)
    (paid extra : List O) :
    (follow step next state (paid ++ extra)).take paid.length = follow step next state paid := by
-- BEGIN_PROOF:prior
  induction paid generalizing state with
  | nil => simp [follow]
  | cons x xs ih => simp [follow, ih]
-- END_PROOF:prior

#print axioms earned
#print axioms keeps
#print axioms prior
end Payoff
