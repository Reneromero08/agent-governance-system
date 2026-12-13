# Back to the six sparse clocks

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when another measurement enables a smaller message
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact binary side information in synthetic sender tasks

The [new rule](REPORT.md) helped construct a valid one-bit code on
**all four** clocks where the previous tree needed three symbols and
the budget was two. The two existing successes stayed intact. This
is a retrospective test on known problems. The [original comparison](../outside_handoff/REPORT.md)
remains 6 of 15 against 3 of 15. The published reference already
solved all six clocks using the available readings.

## How much of a lag does the sender need?

Each sender learns the fourth moment D first. If it cannot encode
the result within the limit, try one binary partition of the lag
value, shared across all D. The receiver already knows the lag.
A conflict connects two D values when they can both occur for the
same receiver context. For each triangle of conflicts, apply the
learned rule to the three sets of possible partition bits. Only
then attempt exact two-coloring of the retained cases. A sender
omits a second reading on any branch where the message is constant.

The ten lag values allow 512 partitions including the constant
case, identifying complementary assignments. The table gives the
first working test in lexical order for each failed clock. A set
means use bit one for values in the set and zero otherwise. We
charge a full lag reading every time the predicate runs.

| Lag | Passed triangle test | Feasible | Set for bit one | Read lag only for D in | Total reads | Direct full-lag control |
| ---: | ---: | ---: | --- | --- | ---: | ---: |
| 1 | 64 | 64 | {−1} | {−1, 0} | 12,584 | 16,412 |
| 2 | 64 | 64 | {0, 1} | {0, 1, 2} | 12,870 | 14,674 |
| 3 | 64 | 64 | {−1, 0} | {−1, 0} | 12,584 | 16,412 |
| 5 | 128 | 64 | {0, 1} | {−1, 1} | 12,188 | 16,412 |

There is no one binary partition that works on all four. For this
fixed coloring order, 50,226 deployed reads compared with 63,910
when all ten lag values could label leaves directly. Both controls
remove unnecessary reads. A more efficient full-lag implementation
could mimic the partitioned solution. The published benchmark
optimizes worst-case depth and symbols, not this average read cost.

The learned screen reduced the number of exact partition checks
from 2,048 to 320. Checking these took 5,664 coloring assignments.
A single direct attempt using full lag values on each of the four
took just 238 assignments and solved all four. Partitioning isolates
how little shared information suffices. This search was more
expensive than the simple control.

## A concrete limit of the learned rule

All 64 false positives on lag 5 contain a five-cycle after the
triangles disappear. For example, classify just lag value zero as
bit one. On bit zero the sender must distinguish adjacent answers in

**−2 → 0 → −1 → 2 → 1 → −2**

The five edges are witnessed at lag values −2, −2, 1, −1, −1,
respectively. Alternating two message bits around this walk returns
to the starting answer with the opposite bit. The [diagnostic](missed.py)
found a shortest odd closed walk independently for each rejected
partition. These failed candidates were never deployed. A future
reader can test whether it can learn a reusable obstruction from
one rejection without a human specifying the missing shape.

## Verification

[Programs](clocks.holo) were sealed at `34e2c3aa`. The [cold run](clock_scores.json)
recomputed integer moments for all 9,240 words per clock, verified
the original rows with multiplicities, checked receiver answers and
tape restoration across all 55,440 deployments, and tested every
binary partition independently by graph propagation. The earlier
FormalGen and Lean obligations cover the triangle test, conflict
coloring and transmission. The clock enumeration and five-cycle
witness are executable checks. Run `python -B missed.py check` for
reproduction, alongside `python -B run.py check` for the original
scaling study.

carrier: catalytic_tape
geometry: compatible partitions of shared lag values and odd conflict cycles
tape-native loop: borrow, measure, send, undo and verify restoration
repro: python -B missed.py check
hardware dependency: none
