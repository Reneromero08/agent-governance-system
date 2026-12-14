/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_loan.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer redundant paid information and reuse it during search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: structured history, fixed noise limit and supplied residual coding language
-/
import Std
set_option autoImplicit false
namespace PaidLoan

-- Each coordinate is (anchor prediction, other prediction, paid bit).
abbrev Row := Bool × Bool × Bool
def dist (p : Row) : Nat := if p.1 == p.2.1 then 0 else 1
def first (p : Row) : Nat := if p.1 == p.2.2 then 0 else 1
def second (p : Row) : Nat := if p.2.1 == p.2.2 then 0 else 1
def joint (p : Row) : Nat := dist p * first p
def count (f : Row → Nat) (xs : List Row) : Nat := (xs.map f).sum

theorem conservation (xs : List Row) :
    count dist xs + count first xs = count second xs + 2 * count joint xs := by
-- BEGIN_PROOF:conservation
  induction xs with
  | nil => rfl
  | cons p ps ih =>
    have pt : dist p + first p = second p + 2 * joint p := by
      obtain ⟨a,b,c⟩ := p
      cases a <;> cases b <;> cases c <;> decide
    simp only [count,List.map_cons,List.sum_cons] at *
    omega
-- END_PROOF:conservation

theorem recover (xs : List Row) :
    (count dist xs + count first xs - count second xs) / 2 = count joint xs := by
-- BEGIN_PROOF:recover
  have h := conservation xs
  omega
-- END_PROOF:recover

theorem keep (q index capacity : Nat) (fits : index < capacity) :
    (q * capacity + index) % capacity = index := by
-- BEGIN_PROOF:keep
  rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt fits]
-- END_PROOF:keep

theorem readBack (q index capacity : Nat) (fits : index < capacity) :
    (q * capacity + index) / capacity = q := by
-- BEGIN_PROOF:readBack
  rw [Nat.mul_comm, Nat.mul_add_div (by omega : 0 < capacity), Nat.div_eq_of_lt fits, Nat.add_zero]
-- END_PROOF:readBack

#print axioms conservation
#print axioms recover
#print axioms keep
#print axioms readBack
end PaidLoan
