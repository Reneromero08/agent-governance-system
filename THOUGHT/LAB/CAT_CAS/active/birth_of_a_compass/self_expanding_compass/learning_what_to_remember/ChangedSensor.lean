/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_sensors.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, change how to probe when the sensor model fails
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed noiseless anonymous devices with one binary answer per query
-/
import Std
set_option autoImplicit false

namespace ChangedSensor

-- The two input flags record whether a question includes at least
-- one active name and whether it omits at least one, respectively.
def readBit (all inside outside : Bool) : Bool :=
  if all then !outside else inside

-- No active names outside the parent. When the two answers agree,
-- both children are occupied and the device type becomes determined.
theorem partition (all l r : Bool) (live : (l || r) = true) :
    let x := readBit all l r
    let y := readBit all r l
    (x = y -> l = true /\ r = true /\ (!x) = all) /\
    ((x != y) = true -> l = x /\ r = y) := by
-- BEGIN_PROOF:partition
  revert live
  cases all <;> cases l <;> cases r <;> decide
-- END_PROOF:partition

-- A known active sibling lies outside. The selected probes are
-- right plus outside for containment, right alone for overlap.
theorem witness (all l r : Bool) (live : (l || r) = true) :
    let x := if all then readBit all (r || true) l
                    else readBit all r (l || true)
    (if x then r else l) = true := by
-- BEGIN_PROOF:witness
  revert live
  cases all <;> cases l <;> cases r <;> decide
-- END_PROOF:witness

-- Query the two witnesses for containment, the remainder for overlap.
theorem finalTest (all extra : Bool) :
    let x := if all then readBit all true extra else readBit all extra true
    (x = all <-> extra = false) := by
-- BEGIN_PROOF:finalTest
  cases all <;> cases extra <;> decide
-- END_PROOF:finalTest

-- If the two laws agree on every question for a given pair,
-- neither singleton can be distinguished from that pair.
theorem sameTrace {I : Type} (a b : I -> Bool)
    (same : forall i, (a i && b i) = (a i || b i)) :
    forall i, a i = b i /\ (a i || b i) = a i := by
-- BEGIN_PROOF:sameTrace
  intro i
  have point := same i
  revert point
  cases a i <;> cases b i <;> decide
-- END_PROOF:sameTrace

#print axioms partition
#print axioms witness
#print axioms finalTest
#print axioms sameTrace
end ChangedSensor
