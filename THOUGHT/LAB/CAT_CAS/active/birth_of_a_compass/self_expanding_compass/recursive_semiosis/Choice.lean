/-
FRAME: bridge
CONSTRUCTION INPUTS: visible rows, inherited calibration, goal, two local readings, supplied law prior
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run83.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, select experiments by attainable repairs after failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
-/
import Std
set_option autoImplicit false
namespace Choice83

-- Disjoint masses for only A, both, and only B.
theorem exchange (left both right : Nat) :
    (left + both) + right = (right + both) + left := by
-- BEGIN_PROOF:exchange
  omega
-- END_PROOF:exchange

-- B is best fixed coverage, V includes contingent replies.
theorem premium (Ba Be Va Ve : Int) :
    Va > Ve ↔ (Va - Ba) - (Ve - Be) > Be - Ba := by
-- BEGIN_PROOF:premium
  omega
-- END_PROOF:premium

-- A strict sacrifice must make up the immediate deficit with rescues.
theorem rescue (pa pm ra rm : Int) (cost : pa < pm)
    (wins : pa + ra > pm + rm) : ra - rm > pm - pa ∧ ra > rm := by
-- BEGIN_PROOF:rescue
  omega
-- END_PROOF:rescue
#print axioms exchange
#print axioms premium
#print axioms rescue
end Choice83
