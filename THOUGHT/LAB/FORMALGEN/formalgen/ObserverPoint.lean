-- Loaded after EntropyPoints, ClockPoint and CostPoints by the point verifier.
namespace FormalGen.Point

-- These checks reuse the independent Bell and history examples and the
-- two reset computations. The history uses unitary sequential steps.
theorem check_observer_examples :
    eh04Point 0 4 4 (-4) 4 ∧ eh07Point 0 0 1 3 8 ∧
    eh05Point 0 300 0 0 0 ∧
    eh05Point 1 300 (28709789 / 10^28) (28709789 / 10^28) 28 := by
  unfold eh04Point eh07Point eh05Point
  decide +kernel
#print axioms check_observer_examples

-- In the frame of the sequential unitaries the FK propagation term
-- on each adjacent pair is the difference of the history weights.
def observerPoint (h conditional globalBits control tape tracked bath ticks : Rat) : Prop :=
  tape = 6 ∧ h = tape ∧ conditional = -4 ∧ conditional < 0 ∧
  tracked = 3 ∧ bath = 6 ∧ 0 ≤ control ∧ control ≤ 1 ∧ control * bath = tracked ∧
  globalBits = 0 ∧ ticks = 8 ∧
  ∀ i j : Fin 8, i.val + 1 = j.val → clockSlice i i - clockSlice j j = 0

def readoutPoint
    (globalBits control heat survival temp erased successes trials reset places : Rat) : Prop :=
  globalBits = 0 ∧ control = 1/2 ∧ temp = 300 ∧ erased = 0 ∧ heat = 0 ∧
  reset = 28709789 / 10^28 ∧ places = 28 ∧ heat < reset ∧
  trials = 3 * 200 ∧ successes = trials ∧ survival * trials = successes

end FormalGen.Point
