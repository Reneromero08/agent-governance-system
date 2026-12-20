# Reader 84 | Can an old failure solve a new problem?

FRAME: bridge
CONSTRUCTION INPUTS: visible source rows, source action and feedback, then fresh state and changed goal, supplied law prior
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run84.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer one failed intervention across states and roles
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport

Research-Gate: diagnostic single frozen comparison
[Plan](../../../../../_research/gates/compass-semiosis/007.plan.json)

Use grade80.scene with 256 fresh seeds each from 784000 and 785000.
Reuse Reader 83 first choice for each of 30 ordered source goals
on six visible rows (origin and first five non-neighbors). Charge one
source intervention. Preserve its switch and the two changes, no other
responses. Freeze all source actions and readings before generating
destinations. Keep only failures for transfer, without filtering by
solvability. No sharing across goals. Source successes cost a flip too.

Afterward select the first state in shuffled order at distance three
(near) or five (far) from origin whose closed one-step neighborhood
misses every visible source row and the test. Reveal its six current
lamps and the new goal. Old guard becomes target. Choose fresh guard
uniformly from four unrelated lamps by shuffling sorted remaining indices
with Random(100*seed+6*t+g), taking the first. For a null use the
second of these four as target with the same new guard.

One forced terminal switch, no sandbox at destination. Score actual
target changes with guard preserved. Lowest index ties. Supply the same
independent sparse prior as Reader 82. Retain the source guard change
alone, conditioning on visible rows, new origin and that measured bit.
Verify decisions against conditioning on both old readings. Compare exact
conditioning on failure alone, erasing both readings and failure status
while retaining the selected switch, repeating the switch, and repeating
if old guard changed else excluding it and using the best erasure score.
Charge feedback bits separately from shared source context and failure
eligibility. Test whether a disjoint goal ignores both source readings.
Count paired gains, harms, action changes and transfers to a different
switch. Stop on either missed margin. No tuning.

Geometry: different physical rows may share a projected truth-table cell.
Tape-native loop: reopen stored source codes before revealing new tasks.
Hardware dependency: none.
