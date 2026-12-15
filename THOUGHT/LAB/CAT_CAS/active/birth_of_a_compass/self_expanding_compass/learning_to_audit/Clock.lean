/-
FRAME: calibration
CONSTRUCTION INPUTS: matched paid practice, then only the chosen action's site and fee
VERIFICATION INPUTS: independent rows, unchosen outcomes, exact references and rollback
CARRIER: catalytic_tape
REPRO: python -B run43.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which evidence to discard and when to build a new clock
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows and a charged software search
-/
import Std
set_option autoImplicit false

namespace Clock

-- Each recovery assumes a faithful sign or an erasure, represented by zero.
def fill (p recent past : Int) : Int :=
  if recent = 0 then p * past else recent

theorem repair (s p a b : Int)
    (unit : p * p = 1)
    (left : a = 0 ∨ a = s)
    (right : b = 0 ∨ b = p * s)
    (seen : a ≠ 0 ∨ b ≠ 0) :
    fill p a b = s := by
-- BEGIN_PROOF:repair
  by_cases e : a = 0
  · have f := right.resolve_left (seen.resolve_left (by simp [e]))
    simp only [fill, e, ite_true, f, ← Int.mul_assoc, unit, Int.one_mul]
  · simp only [fill, e, ite_false]
    exact left.resolve_left e
-- END_PROOF:repair

theorem forecast (s p a b next : Int)
    (unit : p * p = 1)
    (left : a = 0 ∨ a = s)
    (right : b = 0 ∨ b = p * s)
    (seen : a ≠ 0 ∨ b ≠ 0) (law : next = p * s) :
    p * fill p a b = next := by
-- BEGIN_PROOF:forecast
  rw [repair s p a b unit left right seen, law]
-- END_PROOF:forecast

-- Two faithful nonzero entries at this offset fix the polarity uniquely.
theorem polarity (a b p q : Int) (obs : a ≠ 0)
    (one : b = p * a) (two : b = q * a) :
    p = q := by
-- BEGIN_PROOF:polarity
  exact Int.eq_of_mul_eq_mul_right obs (one.symm.trans two)
-- END_PROOF:polarity

theorem blind : fill 1 0 0 ≠ 1 ∧ fill 1 0 0 ≠ -1 := by
-- BEGIN_PROOF:blind
  decide
-- END_PROOF:blind

end Clock
#print axioms Clock.repair
#print axioms Clock.forecast
#print axioms Clock.polarity
#print axioms Clock.blind
