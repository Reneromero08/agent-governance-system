/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, model the work of repairing expensive measurements and reuse the model on unfamiliar geometry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary sensor recipes and software network transfer
-/
import Std
set_option autoImplicit false
namespace Prices

theorem same {V R : Type} (add : V → V → V) (observe : V → R)
    (plus : R → R → R) (zero : R) (law : ∀ a b, observe (add a b) = plus (observe a) (observe b))
    (right : ∀ x, plus x zero = x) (a v : V) (silent : observe v = zero) :
    observe (add a v) = observe a := by
-- BEGIN_PROOF:same
  rw [law,silent,right]
-- END_PROOF:same

theorem retain (a b suffix : Nat) (better : a ≤ b) :
    a + suffix ≤ b + suffix := by
-- BEGIN_PROOF:retain
  exact Nat.add_le_add_right better suffix
-- END_PROOF:retain

theorem independent (r : Nat) :
    (2^r - 1) + 2^r = 2^(r+1) - 1 := by
-- BEGIN_PROOF:independent
  have h : 0 < (2:Nat)^r := Nat.pow_pos (by decide)
  rw [Nat.pow_succ]
  omega
-- END_PROOF:independent

theorem dependent (r b : Nat) :
    (2^r - 1) + b * 2^r = (b+1)*2^r - 1 := by
-- BEGIN_PROOF:dependent
  have h : 0 < (2:Nat)^r := Nat.pow_pos (by decide)
  rw [Nat.add_mul, Nat.one_mul]
  omega
-- END_PROOF:dependent

#print axioms same
#print axioms retain
#print axioms independent
#print axioms dependent
end Prices
