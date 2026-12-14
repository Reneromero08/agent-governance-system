/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inquiry_again.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn where to probe from unresolved error corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite set queries and a fixed learned two-state discrepancy rule
-/
import Std
set_option autoImplicit false

namespace FutureQuestions

-- t and u count weighted target predictions, b and c larger
-- predictions. Lower loss favors separating different predictions.
def loss (t u b c : Int) := 2*(t-u)*(t-u)+13*(t-u)*(b-c)
def gain (t u b c : Int) := 8*t*u+26*(t*c+u*b)

theorem accounting (t u b c : Int) :
    loss t u b c + gain t u b c = 2*(t+u)*(t+u)+13*(t+u)*(b+c) := by
-- BEGIN_PROOF:accounting
  unfold loss gain
  grind
-- END_PROOF:accounting

theorem comparison {t u b c x y w z : Int} (h : t+u=x+y) (k : b+c=w+z) :
    loss t u b c <= loss x y w z ↔ gain x y w z <= gain t u b c := by
-- BEGIN_PROOF:comparison
  have p := accounting t u b c
  rw [h,k] at p
  have e := p.trans (accounting x y w z).symm
  omega
-- END_PROOF:comparison

-- Surviving worlds with no disagreement yet are clean. An already
-- spent world can stay only on a matching bit.
theorem partition (errors : Nat) (diff : Bool) :
    (errors + diff.toNat = 1) ↔
    (errors = 1 ∧ diff = false) ∨ (errors = 0 ∧ diff = true) := by
-- BEGIN_PROOF:partition
  cases diff <;> simp
-- END_PROOF:partition

-- Each full schedule keeps one vote even if the path terminates early.
theorem conservation (unused spentY spentN k : Nat) :
    unused*(k+2) + spentY + spentN =
      unused*(k+1) + spentY + (unused + spentN) := by
-- BEGIN_PROOF:conservation
  simp only [Nat.mul_succ]
  omega
-- END_PROOF:conservation

#print axioms accounting
#print axioms comparison
#print axioms partition
#print axioms conservation
end FutureQuestions
