# Can an observer replace a calibration bit?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 trade reliable calibration for installed copies while leaving the wiring hidden
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration

Start with the eight-family [wiring study](../wiring_invariance/README.md)
at `235204bd`. With 28 copies and one faulty deployment answer, eight
calibration answers were insufficient for robustness to changing wiring
or identical transcripts under faults. Nine were sufficient. The earlier
repair extended five leaves of the original eight-answer tree.

## Test before measurement

Preserve the 315 wirings, addressable families, 16 targets, available
questions, known local frequencies and reliable calibration. A copy
answers one adaptive binary predicate at its own receiver. It may be
used once. At most f of the deployed answers may be inverted. Bound
calibration and installed copies in the worst case. Do not charge
deployment depth to the copy bound beyond the single-use restriction.
Report the reply counts of constructed controllers.

1. First hold the old eight-answer tree fixed. On those five leaves
   try adding one copy to the old placement, keeping every original
   purchase. Compare with allowing a redesign. Check all other leaves
   as well. No extra calibration during deployment.
2. Allow a new calibration tree. Compute the minimum worst-case inventory
   for each allowance from zero through nine reliable answers. Compare
   correctness when the wiring can change between replies with the
   stronger demand for identical deployment transcripts at fixed target
   and fixed bad copies. Condition on the calibration answers. Include
   the zero-error and one-error cases. Seek a construction and a lower
   bound for general nonnegative integer f. Separate proofs, finite
   measurements and open intervals.
3. Test whether the outside intersection obstruction in the previous
   proof predicts the minimum inventory. It bounds how many families
   can have just 2f+1 copies. Its sufficiency is open. Do not infer
   sufficiency for arbitrary calibration leaves from agreement on
   optimized worst-case costs.

Construct policies using only the available answers and measurements.
Independently check negative results. Replay every positive strategy
from freshly named instruments, including unused faulty copies for
one error, and verify all possible replies under switching. Hold the
target fixed. Apply counterfactual controls to any new structural claim.
Label additional tests as exploratory.

carrier: catalytic_tape
geometry: external letter supports, installed copies and calibration costs
tape-native loop: borrow, disturb, extract, restore, calibrate, place, verify and replay
repro: python3 -B experiment.py --check
hardware dependency: none
