/-
Post-hoc scoring identity. No new learner or test fit.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Reliability.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning when to audit a preferred question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
-/
import Std
set_option autoImplicit false
namespace Reliability

-- A predicts a sign at each position. Assign probability a/d to A's
-- sign everywhere. With k disagreements, divide this loss by 16*d*d.
def loss (a d k : Int) :=
  (16-k)*(d-a)*(d-a) + k*a*a

theorem decompose (a d k : Int) :
    16 * loss a d k =
      (16*a-(16-k)*d)*(16*a-(16-k)*d) + k*(16-k)*d*d := by
  unfold loss
  grind

theorem best (a d k : Int) : k*(16-k)*d*d <= 16 * loss a d k := by
  rw [decompose]
  have sq (x : Int) : 0 <= x*x := by
    by_cases hx : 0 <= x
    case pos => exact Int.mul_nonneg hx hx
    case neg =>
      have hn : 0 <= -x := by omega
      have hh := Int.mul_nonneg hn hn
      grind
  exact Int.le_add_of_nonneg_left (sq _)

-- For two flips keep the A sign with probability 7/8. For eight
-- flips its best common reliability is 1/2. Neither rate is observed.
theorem two_flips : 64 * loss 7 8 2 = 7 * (16*8*8) := by decide
theorem eight_flips : 4 * loss 1 2 8 = 16*2*2 := by decide

end Reliability
#print axioms Reliability.decompose
#print axioms Reliability.best
#print axioms Reliability.two_flips
#print axioms Reliability.eight_flips
