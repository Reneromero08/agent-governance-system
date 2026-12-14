/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_stop.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recover a safe stopping rule for composite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
-/
import Std
set_option autoImplicit false
namespace Stopping

def gain (n k : Nat) := k * (n-k)

def finished (n k : Nat) := 2*k+1 ≥ n

-- Once a bit is positive, an OR extension cannot turn it off.
theorem grows (a b : Bool) : a.toNat ≤ (a || b).toNat := by
-- BEGIN_PROOF:grows
  cases a <;> cases b <;> decide
-- END_PROOF:grows

theorem delta (n k j : Nat) (order : k ≤ j) (bound : j ≤ n) :
    gain n k + (j-k)*(n-j) = gain n j + (j-k)*k := by
-- BEGIN_PROOF:delta
  unfold gain
  have h : n-k = (n-j)+(j-k) := by omega
  have e : j*(n-j) = k*(n-j)+(j-k)*(n-j) := by
    rw [← Nat.add_mul, Nat.add_sub_of_le order]
  rw [h, Nat.mul_add, Nat.mul_comm k (j-k)]
  omega
-- END_PROOF:delta

-- This criterion is for the current prefix against any possible
-- continuation. It does not assume that every size is physically reachable.
theorem safe (n k j : Nat) (stop : finished n k) (order : k ≤ j) (bound : j ≤ n) :
    gain n j ≤ gain n k ∧
    (gain n j = gain n k → (k = j ∨ (2*k+1 = n ∧ j = k+1))) := by
-- BEGIN_PROOF:safe
  unfold finished at stop
  by_cases same : k = j
  · subst j
    simp
  have h := delta n k j order bound
  have h₁ : n-j ≤ k := by omega
  have h₂ := Nat.mul_le_mul_left (j-k) h₁
  constructor
  · omega
  intro equal
  by_cases less : n-j < k
  · have h₃ := Nat.mul_lt_mul_of_pos_left less (show 0 < j-k by omega)
    omega
  · omega
-- END_PROOF:safe

theorem sharp (n k : Nat) (wait : ¬ finished n k) :
    k+1 < n ∧ gain n k < gain n (k+1) := by
-- BEGIN_PROOF:sharp
  unfold finished at wait
  have h := delta n k (k+1) (by omega) (by omega)
  rw [show k+1-k = 1 by omega, Nat.one_mul, Nat.one_mul] at h
  omega
-- END_PROOF:sharp

#print axioms grows
#print axioms delta
#print axioms safe
#print axioms sharp
end Stopping
