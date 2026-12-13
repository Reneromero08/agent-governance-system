/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use the surviving family to learn which challenge improves a later decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software phase decks with two inherited planners and public calibration data
-/
import Std
set_option autoImplicit false
namespace Limit

-- Substitute U = n * r^2 and D = q * (r - 1). The strongest
-- pure within-context comparison has effective multiplier 47.
theorem limiting_vote (u d : Nat) :
    32 * (6 * u - 2 * d) > 47 * (4 * u) ↔ 16 * d < u := by
-- BEGIN_PROOF:limiting_vote
  omega
-- END_PROOF:limiting_vote

-- With a positive defect, matching a ratio can miss exact coverage.
theorem missed (u d : Nat) (h : 16 * d < u) (p : 0 < d) :
    32 * (6 * u - 2 * d) > 47 * (4 * u) ∧ 6 * u - 2 * d < 6 * u := by
-- BEGIN_PROOF:missed
  omega
-- END_PROOF:missed

#print axioms limiting_vote
#print axioms missed
end Limit
