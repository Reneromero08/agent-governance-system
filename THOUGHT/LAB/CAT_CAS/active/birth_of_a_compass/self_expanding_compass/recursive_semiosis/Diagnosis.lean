/-
FRAME: bridge
CONSTRUCTION INPUTS: visible rows, training interventions, current lamps, target, guard and price
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run81.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, value causal tests by guarded control
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
-/
import Std
set_option autoImplicit false
namespace Diagnosis81

-- a and b are success and failure weights, fee is already scaled.
theorem value (a b fee : Int) :
    10*a - fee - max 0 (10*a - 10*b) = min (10*a) (10*b) - fee := by
-- BEGIN_PROOF:value
  omega
-- END_PROOF:value

theorem ceiling (a b fee : Int) (cost : fee ≥ 5*(a+b)) :
    10*a - fee ≤ max 0 (10*a - 10*b) := by
-- BEGIN_PROOF:ceiling
  omega
-- END_PROOF:ceiling
#print axioms value
#print axioms ceiling
end Diagnosis81
