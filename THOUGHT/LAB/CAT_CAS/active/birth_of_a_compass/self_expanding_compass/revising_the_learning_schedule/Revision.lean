/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how much to spend building a model and when to trust it from one-bit observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with supplied duration and prediction operators
-/
import Std
set_option autoImplicit false

namespace Revision

-- A full-price comparison must include all three differences.
theorem account (a b c d e f : Int) :
    (a + b + c) - (d + e + f) = (a-d) + (b-e) + (c-f) := by
-- BEGIN_PROOF:account
  omega
-- END_PROOF:account

-- Scoring before observing the next reply makes continuation
-- independent of any unobserved extension of a common history.
theorem past {A B : Type} (choose : List A → B) (paid x y : List A) :
    choose ((paid ++ x).take paid.length) = choose ((paid ++ y).take paid.length) := by
-- BEGIN_PROOF:past
  simp
-- END_PROOF:past

-- Once the oldest contribution leaves a full window, none of it
-- should survive in the trust statistic.
theorem forget (early fresh : Int) (rest : List Int) :
    (early :: rest).sum + fresh - early = (rest ++ [fresh]).sum := by
-- BEGIN_PROOF:forget
  simp
  omega
-- END_PROOF:forget

-- For a single paid reply the relative score does not require
-- observing how another order would have performed.
theorem difference (c h y : Int) :
    (c-y)*(c-y) - (h-y)*(h-y) = (c-h)*(c+h-2*y) := by
-- BEGIN_PROOF:difference
  rw [show (2:Int)*y = y+y by omega]
  simp only [Int.sub_mul, Int.mul_sub, Int.mul_add,
    Int.mul_comm y h, Int.mul_comm y c, Int.mul_comm h c]
  omega
-- END_PROOF:difference

#print axioms account
#print axioms past
#print axioms forget
#print axioms difference
end Revision
