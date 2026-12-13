# The Compass learned when to wait, then a duplicate question broke the rule

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer when to commit or defer a second question from a joint obstruction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed public software catalogues and active programs in restored phase memory

**The registered scale test failed.** The new controller solved 128/128
small devices and 97/128 larger ones. A simple check on the same public
catalogues solved all 256. The [updated weights](route.holo) are a
research candidate. Keep both archived procedures and the parent intact.

## Which change did the learner make?

One inherited procedure asks a question, then uses the reply to choose
the second question. The other picks both questions together.
The [previous study](../growing_rules/REPORT.md) exposed a case where
the second procedure lost every case the first could solve.

I supplied a check for incompatibility across a collection, a grammar
for choosing between the two procedures, and the optimization and
admission logic. The learner received shuffled public catalogues.
It kept a mask of every program that still succeeded. Of 23,544
programs, 6,198 survived the first device, 5,886 the second and
third, and zero the fourth. It isolated devices 2 and 3, counting from
zero. They admit 6,198 and 2,394 programs separately and none jointly.
The packet keeps both catalogues and all four sets. Independent tree
construction verified every mask over 94,176 attempts.

The controller tested 14,040 conditions. It selected a comparison
using the number of unordered state pairs separated by each
measurement, ignoring which decisions those states require. Write
`m` for the **minimum** separated by one question and `p` for the
minimum separated by a pair of questions. On these matched devices,
where every question costs one, it commits to a pair when
`2p ≥ 3m` and waits otherwise. The full rule is score 18, multiplier
12, reversed direction. The minimum appears because the learner
maximized a negative count per unit price.

The choice succeeded on 24/24 training and 32/32 validation devices,
against 16/32 for either archived procedure. The conflict search cost
2,560,176 component scores. Each guard search used another 38,880
component scores plus comparisons. The fit used 1,272 derivative rows
and changed 2,096 native EIGEN_BUDDY parameters to store a 15-bit
condition. Removing the neural tie preference selected another
expression but produced the same choices on all 256 matched devices.
There is no measured advantage from inherited priorities here.

## Results after cold restart

| Fresh devices | Wait | Commit | Learned | Reset priority | Direct check | Exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched, 2 contexts, 5 addresses (128) | 64 | 64 | 128 | 128 | 128 | 128 |
| Matched, 6 contexts, 12 addresses (128) | 68 | 64 | 97 | 97 | 128 | 128 |
| Misleading alternatives (32) | 13 | 32 | 32 | 32 | 32 | 32 |
| Tied profiles (32) | 16 | 32 | 16 | 16 | 32 | 32 |
| Tied profiles at scale (32) | 6 | 32 | 6 | 6 | 32 | 32 |
| Adaptive second question (32) | 32 | 0 | 0 | 0 | 32 | 32 |

Every matched pair has identical individual score profiles in order.
Even choosing the better common procedure in hindsight for each pair
would give 64 and 68. The learner used joint profiles and exceeded
both ceilings. The separate direct check commits if an affordable
fixed pair separates every conflict within each context. It otherwise
waits. This used the same information and achieved the best attainable
scores here. Its success gives no general guarantee for other tasks.

On the first level the gain over either procedure was 50 percentage
points, 64 wins and zero losses. All 64 independent pair differences
were identical. At scale the gain over waiting was 22.66 points
(43 wins, 14 losses, paired 95% bootstrap interval 14.06 to 30.47).
Over committing it was 25.78 points (50 wins, 17 losses, interval
17.19 to 33.59). The [protocol](PROTOCOL.md) required at least 25
points versus each at both levels. Four scaled pairs allowed waiting
to solve both members. We counted all pairs.

The controller inspected 1,920 and 9,984 root options respectively,
then spent 1,560 and 6,867 option scores building the chosen trees.
Waiting alone spent 1,368 and 4,108. All readers had the same maximum
of two paid readings per path. The [scores](scores.json) charge
planning separately from the deployed readings. No second attempt
was permitted. All 16 impossible cases were refused, all 16 silent
cases cost zero, and all 16 familiar cases succeeded.

## Does a redundant instrument change a decision?

After scoring I [appended a copy](duplicate.py) of the first physical
address. I checked that the public partition family was unchanged,
that both stored procedures built byte-identical trees, and that
their original deployment receipts applied. Only the choice of
procedure could change. No parameters were fit in this diagnostic.

| Same 128 devices | Original | Copy added | Equal partitions merged for selection | Direct check throughout |
| --- | ---: | ---: | ---: | ---: |
| Small | 128 | 64 | 64 | 128 |
| Larger | 97 | 68 | 64 | 128 |

On the first level the choice changed 64 times and lost every one.
At scale it changed 61 times, losing 43 and gaining 14. Duplicating
a question introduces a pair whose separation equals a single
question's. This can change the minimum without adding any information.
Removing equal partitions including sign reversals also destroys a
cue in the original sample. This is a shortcut. Simple deduplication
alone does not repair it. [Every choice](duplicate.json) is recorded.

## Evidence and next test

The [protocol and generator](matched.py) were committed at `549a5d83`,
the learner and verifier at `8ab307b0`, the policy at `ec9cde6a` and
the [trees](trees.holo) at `a9047e77`. With Lab Python and Lean
4.35.0, run `python -B run.py check` and `python -B duplicate.py check`.
[FormalGen and Lean](Route.lean) verify four implications about equal
inputs, disjoint solutions, budgeting and restoration. The finite
search, [deployments](cold.json), parameter retention and rollback
have empirical checks. The proof does not certify the learning process.
The admission rule accepted a poor predictor of when to wait even
though the original procedure remains decodable and usable.

The [moonshot](../RECURSIVE_BOUNDARY_EXPANSION.md) remains active.
Preserve competing explanations before fitting. Can the Compass itself
construct a menu that would force incompatible predictions, then
use its own failure to change how it selects the next procedure?
Keep these test outcomes and copies out of training.

carrier: catalytic_tape
geometry: an empty intersection of policies and an unchanged family of response partitions
tape-native loop: borrow, sign, reverse and compare every restored loan during deployment
repro: python -B run.py check
hardware dependency: none
