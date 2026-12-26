# Can the Compass choose its own calibration length?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B sweep.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn a measurement basis from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums

This test resolves a calibration decision. It follows the audit at
`ea8513bc`. Repeating the restricted population experiment with disjoint
seeds left one safe but incomplete graph on a Uniform device, seed 892900.
The empirical screen dropped the link between 2 and 64. First compute
the transitive closure of all surviving implications on the sixteen
repeat Uniform devices after the screen and rich probes. Report graph
recovery and the change in paid readings on exactly those tests.
Implications are between signed answers, so a path must agree on the
middle answer. This is a retrospective diagnostic.

## Active calibration

Change the interface. Supply one new action, a repeatable unit advance
of one preparation relative to a fixed reference. Start with a comparison
of the reference with itself. Each advance returns a new row of anonymous
bits. Preserve the wiring. Give no widths, ceiling, labels or factors to
the learner. Record the first point by which **each** button has returned
to its initial value on a later row. Include the initial row and this last
row, even if it duplicates an earlier row. Freeze the original learner
on this calibration table in shuffled row order. No statistical screening
or extra probes. Independently charge every row and every button.
Use a safety limit of 256 advances and abstain if incomplete.

Compare against stopping one step before the last needed return, and
against losing the reference row after reaching the stopping point.
Also test a malfunction that unknowingly advances by two at a time.
Repeat on eight fresh devices per panel. For panel index j starting at
zero and i from 0 through 7 use seed 912000 + 10000*j + 100*i.
Use panels 2 through 31, 2 through 97, the replacement panel
(94 removed, 101 added), 2 through 127 and 2 through 97 with 94 replaced
by 211. All have their nontrivial divisors available. Expose no panel
index to the learner.

The primary criterion is exact fixed basis and relationship recovery,
all local rules valid under the independent all-shifts audit, and exact
replay on the fresh tests for every unit sweep. Predict each whole row
from paid queries. Draw 256 rich and 256 ordinary tests per device with
replacement, excluding all four calibration sets by response pattern.
Keep identical tests for every arm. Small panels can repeat patterns.
Report comparisons alongside the previous 2,048 rows per device.
Do not claim pulse savings from a comparison count. Seek an arithmetic
coverage proof, including the assumptions needed for the stopping rule.

carrier: catalytic_tape
geometry: anonymous binary partitions of shifted primitive sums
tape-native loop: borrow, disturb, extract, restore, learn, query, replay
repro: python3 -B sweep.py --check
hardware dependency: none
