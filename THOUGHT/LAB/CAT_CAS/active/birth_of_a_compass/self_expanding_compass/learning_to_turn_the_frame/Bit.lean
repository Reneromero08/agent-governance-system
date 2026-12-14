/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which observation failures can be repaired by reversible changes of view
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public permutation actions and noiseless observations
-/
import Std
set_option autoImplicit false

namespace Calibration

-- Row 3 is already unanimous. In row i < 3, exactly shift i
-- (two wirings) produces agreement. Each row and wiring has
-- the same weight in the tested population.
def answer (i w : Nat) : Bool := (i == 3) || (i == w / 2)

def hits (code : Nat → Nat → Bool) : Nat :=
  ((List.range 4).map fun i =>
    ((List.range 6).filter fun w =>
      (List.range 6).all fun v =>
        (code i w != code i v) || (answer i w == answer i v)).length).sum

def fixed (bits : Nat) (_i w : Nat) : Bool :=
  (bits / (2^w)) % 2 == 1

def selected (i w : Nat) : Bool := i == w / 2

set_option maxRecDepth 12000 in
set_option maxHeartbeats 3000000 in
theorem bestFixed : ((List.range 64).map (fun b => hits (fixed b))).max? = some 16 := by
-- BEGIN_PROOF:bestFixed
  decide
-- END_PROOF:bestFixed

theorem oneBit : hits selected = 24 := by
-- BEGIN_PROOF:oneBit
  decide
-- END_PROOF:oneBit

#print axioms bestFixed
#print axioms oneBit
end Calibration
