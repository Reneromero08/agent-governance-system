# Reader 82 | Can a failure change which repair to try?

FRAME: bridge
CONSTRUCTION INPUTS: visible rows, inherited calibration, goal, two local readings, supplied law prior
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run82.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise action rankings after a failed experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport

Research-Gate: diagnostic one frozen trial
[Registration](../../../../../_research/gates/compass-semiosis/005.plan.json)

Use grade80.scene on 256 seeds from 780000 with six visible rows and
256 from 781000 with twelve. Include order[0], then take the first
remaining non-neighbors. Stress only 64 dense seeds from 794000 with
six rows. Every machine resets for all 30 ordered target and guard pairs.
Reuse Reader 81 full counts from control81.holo. Take its highest rated
switch, ties lowest index throughout. Force one sandbox flip at price one
and one final execution per goal. On success repeat the first switch.
On failure try one different switch. No further feedback. Net credits
equal twenty times total successes less eleven times goals.

Candidate observes target and guard changes. Supply the sparse generator
prior, never actual masks or truth tables. Each lamp independently draws
a uniform size 1..4, uniform subset and independent fair cell labels.
Condition on visible rows and the observed change pattern. Maximize the
posterior chance of target change with guard stable. Compare binary
failure only (sum joint masses over the three failure patterns), unchanged
posterior with first switch excluded, and inherited runner-up. Score the
best whole rival per panel. Dense negative control uses only the full
eight-bit mask, hence independent rows. Also report sparse misspecification
on dense data, default to uniform for impossible fits and static choice
for zero-mass branches. Count paired gains and harms. Stop after one trial.

A pattern can add value only when no single fallback maximizes all
positive-mass branches. At most one repair per first failure can be gained.
Geometry: shared projections across possible interventions.
Tape-native loop: reopen the inherited register and check restoration.
Hardware dependency: none.
