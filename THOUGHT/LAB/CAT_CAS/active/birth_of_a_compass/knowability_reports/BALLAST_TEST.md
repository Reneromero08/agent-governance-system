# Ballast | Which readings make future experiments possible?

FRAME: calibration
OFF-FRAME: bounded observations of unknown additive actuators
CARRIER: catalytic_tape
REPRO: python3 -B audit_ballast.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning which safe experiments generate new safe experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim

Research-Gate: diagnostic protocol for compass-counterfactual/016

[Goal](GROWTH_TEST.md) · [Substitution test](canopy.md) ·
[Plan](../../../../_research/gates/compass-counterfactual/016.plan.json)

## Contract

Calibrate the requested actuator by measuring it, or if impossible return
every attainable calibration with a closed set certificate. Each of 18
independent loads equals a public integer offset plus an unknown residual.
In one dimension residuals are either sign of 1. In two dimensions they
are either the four corners of the unit square centered at zero with
coordinates ±1, or the four signed unit axes. The alphabet is public.
One can add or subtract each actuator at most once per command. No other
operations touch the device. A reading is legal only if all assignments
consistent with experience keep every component in [−1,1]. It returns
the signed sum. Pay one per participating handle and four per scalar
answer, including the target. Limit 18 readings and 171 contacts per
device. Record planner CPU, replay CPU and persistent storage separately.

Every legal informative read uses exactly one unresolved handle. Even
one coordinate ranges over a span of four with two such handles. With
one unknown, safety forces exact cancellation of its nominal offset.
The residual then identifies its actual load. Thus a sum table over
measured loads with coefficients −1,0,1 generates the complete menu.
Use shortest recipes, ties fixed by processing acquired handles in
order, retaining old entries then trying plus before minus per old entry,
replacing only on shorter length. Target now if legal. Otherwise prefer
highest score then lowest public handle. No hidden states, phases or
prerequisite edges are supplied to the planner.

## Self-teaching

Initial score is max absolute nominal component. Two other priorities
are minimum L1 distance to either sign of the target and fewest contacts.
Use the same compiler and target override. Train only live and its
independent sign-reversed control. After each solved job try deleting
each auxiliary acquisition, latest first, permanently accepting a deletion
if the surviving sequence can still be synthesized, including the target.
Use only the paid loads. At each discarded decision in the original log
prefer the next surviving acquisition, if then available and auxiliary,
over the discarded one. Make a unit perceptron update when its score
does not strictly win. Features in order are max absolute component, L1
norm, negative distance as above, negative contact count, negative
absolute two-dimensional determinant with the target (zero in one
dimension). Divide spatial features by the maximum of one and maximum
offset norm (max component), determinant by its square, contacts by 18.
Preserve weights via .holo across all jobs. No grader feedback or resets.

## Stream and stop

One run, 24 jobs per named stratum in plan order, one Python Random
per seed in the name. Each job begins with four zero offsets. Draw 14
more independently. For each, draw k uniformly from zero through six
(scalar) or three (planar), inclusive. Draw a magnitude uniformly
from [2^k,2^(k+1)−1], inclusive. Scalar uses this magnitude. Planar draws
a second coordinate uniformly between negative and positive magnitude
inclusive, swaps coordinates if getrandbits(1), and negates the first
resulting coordinate if getrandbits(1). Diagonal maps (a,b) to (a+b,a−b)
and uses corner errors. Axial uses (a,b) and signed axis errors. Shuffle
offsets and request the first largest max-norm handle. Draw a residual
for each via choice in lexicographic order. No filtering, retries or
outcome-driven changes. Lock code before scoring.

Require live to save 12 units on each stratum over the best simple
competitor and frozen initial rule. Any missed margin, cap breach,
unsafe act, wrong certificate or drift in the sign control stops local
tuning. Compare physical recipes and prices under reversal.

## Causal audit, distinct from the price test

From empty knowledge, allow all legal readings simultaneously each round
until saturation. This gives the earliest possible round of every handle
on the realized device. Repeat with each handle's reading suppressed
forever. An indispensable ancestor of the target leaves it unreachable
on omission. Count strict links only between indispensable handles
(including the target), with the parent literally used to compensate the
child and the child unreachable without the parent even at saturation.
Report maximum linked depth and residual walls. Suppressing all signs
while retaining success alone cannot expand the initially legal menu.

Also replace each auxiliary read by each other available auxiliary with
equal contact count at that prefix. Compare minimum additional parallel
rounds to the target granting full replanning, including reacquiring the
omitted observation. Report both directions and ties on reachable jobs.
This comparison tests delay under substitution separately from permanent
loss. Counts on these fixtures do not imply open-ended growth.
