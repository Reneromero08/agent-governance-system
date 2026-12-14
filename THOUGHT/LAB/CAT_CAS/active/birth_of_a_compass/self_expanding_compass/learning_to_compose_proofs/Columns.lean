/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to choose and combine evidence for transferable constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite program synthesis, binary shifts and two held-out laws
-/
import Std
set_option autoImplicit false
namespace Columns

def stripe (j : Nat) : Nat → Nat
  | 0 => 0
  | n+1 =>
    if j = n then ((1 <<< (2^n)) - 1) <<< (2^n)
    else let a := stripe j n
         a ||| (a <<< (2^n))

theorem bit (j n i : Nat) (h : j < n) :
    (stripe j n).testBit i = (decide (i < 2^n) && i.testBit j) := by
-- BEGIN_PROOF:bit
  induction n generalizing i with
  | zero => omega
  | succ n ih =>
    rw [stripe]
    by_cases eq : j = n
    · subst j
      rw [ite_eq_left rfl, Nat.testBit_shiftLeft, Nat.one_shiftLeft, Nat.testBit_two_pow_sub_one]
      by_cases low : i < 2^n
      · simp [Nat.testBit_lt_two_pow low, Nat.not_le.mpr low]
      by_cases high : i < 2^(n+1)
      · have ge : 2^n ≤ i := by omega
        rw [Nat.testBit_of_two_pow_le_and_two_pow_add_one_gt ge high]
        rw [Nat.pow_succ] at high ⊢
        have dif : i - 2^n < 2^n := by omega
        simp [dif, ge, high]
      · rw [Nat.pow_succ] at high ⊢
        have dif : ¬ i - 2^n < 2^n := by omega
        simp [dif, high]
    · have lt : j < n := by omega
      simp only [ite_eq_right eq, Nat.testBit_or, Nat.testBit_shiftLeft, ih _ lt]
      rw [Nat.pow_succ]
      by_cases low : i < 2^n
      · have top : i < 2^n * 2 := by omega
        simp [low,top,Nat.not_le.mpr low]
      · have ge : 2^n ≤ i := by omega
        have same : (i-2^n).testBit j = i.testBit j := by
          simpa [Nat.add_sub_of_le ge] using
            (Nat.testBit_two_pow_add_gt lt (i-2^n)).symm
        have iff : i-2^n < 2^n ↔ i < 2^n * 2 := by omega
        simp [low, ge, same, iff]
-- END_PROOF:bit

end Columns

#print axioms Columns.bit
