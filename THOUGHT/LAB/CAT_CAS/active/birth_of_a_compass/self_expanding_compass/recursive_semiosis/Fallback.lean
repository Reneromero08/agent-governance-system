/-
FRAME: bridge
CONSTRUCTION INPUTS: visible rows, inherited calibration, goal, two local readings, supplied law prior
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run82.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise action rankings after a failed experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
-/
import Std
set_option autoImplicit false
namespace Fallback82

-- A B C are separate branch optima. a b c use the same fallback.
theorem common (a b c A B C : Int) (ha : a ≤ A) (hb : b ≤ B) (hc : c ≤ C) :
    0 ≤ A+B+C-(a+b+c) ∧
    (A+B+C-(a+b+c) = 0 ↔ a=A ∧ b=B ∧ c=C) := by
-- BEGIN_PROOF:common
  omega
-- END_PROOF:common

-- Exact failure does not change ranking if each branch only rescales scores.
theorem rescale (u v w : Nat) (h : u ≤ v) : w*u ≤ w*v := by
-- BEGIN_PROOF:rescale
  exact Nat.mul_le_mul_left w h
-- END_PROOF:rescale
#print axioms common
#print axioms rescale
end Fallback82
