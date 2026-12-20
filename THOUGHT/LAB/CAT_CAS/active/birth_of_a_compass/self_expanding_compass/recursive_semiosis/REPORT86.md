# Reader 86 | The cost of forgetting before the next question

FRAME: bridge
CONSTRUCTION INPUTS: historical anonymous rows and goals, visible source context, one bit, later anonymous readings
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run86.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, anticipate the repair cost of merging failure patterns
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport

Research-Gate: diagnostic stopped below the strongest baseline on both margins

[Protocol](protocol86.md) · [Gate](../../../../../_research/gates/compass-semiosis/009.result.json) · [Counts](counts86.json) · [Decision traces](traces86.json)

## What the forecast bought

Across 7,970 new tasks the Compass made 3,657 successful repairs with
the predicted least costly merge and 3,496 with the predicted most
costly merge. It gained 315 and lost 154 on paired tasks. The model
predicted a difference of 167.81 repairs. The observed difference was
161. The ordering helped in aggregate. It cannot identify the best
memory for each unseen task with certainty.

A simpler rule that minimizes an upper bound made 3,659 repairs. It
needed no hypothetical states. Its chosen code differed from the
planner on 384 tasks. Only 23 of those decisions led to a different
switch and just ten changed success. Four favored planning, six favored
the bound. Neither panel cleared the predeclared 31-repair threshold.
The lab gate stopped local tuning.

## The invariant

Each failed attempt has three possible outcomes. The target and guard
may both stay put (00), only the guard may move (01), or both may move
(11). One bit separates one outcome from the other two. Once the next
problem is visible, let f(i) and g(i) be the joint masses of each of
the two merged outcomes and a successful repair by switch i. The loss is

    max f + max g − max (f + g).

**Forgetting is free exactly when the two outcomes share a best action.**
Even very different explanations can agree on a repair. The loss is
bounded by the smaller outcome mass because a shared action can always
imitate the optimum for the more probable outcome.

[Lean and FormalGen](OmissionCost.lean) verified both statements for
integer scores under their stated hypotheses. Under this simulator's
independence assumptions the loss also vanishes when the reused lamp
does not distinguish the two outcomes. Thus for merged patterns u,v,
an advance bound conditional on failure and visible context is

    min(P(u), P(v)) × P(the reused role differs between u and v).

The role draw is independent of the source response given the assumed
role preference. The bound uses the fitted preference. A coupled
generator could violate this factorization. The proof covers the
decision arithmetic, not the assumed world model.

## An example

On machine 787195 the forecast favored reusing target 3. The estimated
repair losses for retaining the target bit, guard bit and the indicator
for 01 were 0.211%, 0.093% and 0.122%. The planner selected guard 4
before testing switch 1. Neither lamp changed at source state 126.
The future goal at state 134 required changing lamp 4 while preserving
lamp 1. The target-bit forecast chose switch 1 and failed. The guard
bit led to switch 3 and success. The simple bound agreed with the planner.

## Frozen results

| Memory policy | Distance 3, 4,014 tasks | Distance 5, 3,956 tasks | Predicted loss vs full, pooled | Actual loss vs full, pooled |
|---|---:|---:|---:|---:|
| Minimum expected loss |1928|1729|16.37|25|
| Minimum upper bound |1928|1731|16.87|23|
| Maximum entropy |1917|1719|41.85|46|
| Forecast role |1923|1728|18.84|31|
| Always target |1869|1689|124.70|124|
| Always guard |1921|1722|40.23|39|
| Isolate 01 |1854|1695|125.16|133|
| Maximum predicted loss |1820|1676|184.18|186|
| Failure flag alone |1801|1655|—|226|
| Both readings |1944|1738|0|0|

The most costly choice and full feedback are diagnostic references.
The minimum bound won the registered comparison. Against the previous
forecast the planner gained five repairs near and one far. It retained
the guard 5,698 times, target 2,267 times and 01 indicator five times.
All 64 fitted maps and 62 preferred roles matched the hidden settings.
Roles were forecast from eight historical goals per block. The 7/8
persistence rate was supplied. Each bank had 32 shared histories and
256 fresh machines. Counts are finite paired results. Tasks are dependent.

## Verification and costs

[Planner](reader86.py) · [Acquisition](source86.py) · [Scorer](run86.py) · [Predictions](predictions86.json)

The supplied algorithm evaluates the three codes using four hypothetical
locations, two at each distance. It integrates all eight relevant lamp
readings at each hypothetical origin, both roles and four future guards.
No future response was queried. The finite sum is exact for those
locations. It approximates the average over all possible future states.
The fit, policy and masks are engineering inputs. The Compass selected
the merge per case. It did not invent the objective.

The [register](forget86.holo) sealed all policies plus audit records
before destination generation. The 329,994-byte packet reused inherited
EIGEN_BUDDY symbols, with two sets of 16 page reads and 784 weight
queries per set. Each panel used 2,048 historical rows, 256 historical
goals, six visible source rows per machine and 6,144 source flips. Each
failure revealed one new state with one actual terminal action per arm.
Ten arms made 79,700 simulated terminal decisions. Acquisition took
79.87 s and 519,444 KiB peak RSS. Joint scoring took 22.76 s and
29,524 KiB. No standalone timing advantage was measured.

[Packed replay](packed86.py) stripped all other policies and feedback,
recomputed both policies separately from shared context and verified
every code and action from 997 bytes per stream. Source context, failure
eligibility, switch identity and fitted role are shared. No choice tag
is passed. The direct bound uses only the source posterior.
[Audit](audit86.py) checked every terminal outcome and independently
integrated all branches on one source case per block. Trace order is
seed, source pair, destination, later target and guard, actions and wins
in table order. Prediction entries give the cost, bound and entropy
codes, three losses and worst code. Codes 0, 1 and 2 retain target,
guard and 01 respectively.

OpenCode Go deepseek-v4.1-flash supplied three explorations, three drafts
and three reviews. A normalization concern prompted explicit checks of
location-independent source masses and reading sums. Each mask starts
with at least three factors of two for at most three new fair cells.
No integer division loses mass. Replay with AGS Linux Python and Lean
4.35.0 from this directory

    python -B source86.py check
    python -B run86.py check
    python -B audit86.py
    python -B packed86.py
    python -B certify86.py
