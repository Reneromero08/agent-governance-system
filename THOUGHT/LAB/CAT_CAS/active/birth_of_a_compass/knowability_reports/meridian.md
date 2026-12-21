# Meridian | How much of the map did the readings force?

FRAME: readout
OFF-FRAME: anonymous binary diagnosis with individually paid reference cells
CARRIER: catalytic_tape
REPRO: python3 -B audit_meridian.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discovering coordinates from anonymous cuts and checking their consequences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software models, no hardware claim

Research-Gate: diagnostic registered stop on marginal cost with a conditional geometric theorem

[Protocol](MERIDIAN_TEST.md) · [Earlier phase construction](reprise.md) ·
[Plan](../../../../_research/gates/compass-counterfactual/011.plan.json) ·
[Result](../../../../_research/gates/compass-counterfactual/011.result.json)

**The Compass recovered all twelve circular coordinates on six anonymous
panels, including mixtures it never trained on.** It correctly predicted
389,855 binary replies before checking its decisions. All 11,008 diagnoses
used the minimum possible worst-case depth. Growing the landmarks saved
19,137 purchases overall and zero on the two three-ring panels. The
preregistered test required savings in every stratum. Stop local tuning.

## What crossed between environments

The coordinator supplied the reversible Boolean feature class, the search
for a line metric, a greedy merge procedure, landmark sampling and doubling,
interpolation, conversion of ranks to coordinates and a balanced tree builder.
The learner tried all four reversible sign tables using the current cell
and one reference bit on a row. On three small complete single rings,
the raw and complemented readings failed all three tests for a line.
XOR with the reference bit and its complement passed all three. Only
that pair of table indices passed through the [packet](meridian.holo).

On each new panel, both row and column names were shuffled and column
signs randomized. No dimension counts or coordinates were provided.
The learner found groups whose transformed rows were nested sets of
differences from an extreme. It asked where new rows fit among observed
changes, paid for neighboring unresolved cuts and reused new distinctions.
It chose all groups, orders and query paths before grading. The grader
found exact agreement at every point up to axis permutation, shifts and
reflections. One convention for the origin or orientation cannot be learned
from the metric alone. The learner did not invent the metric test.

## The frozen run

Each price includes induction if used, reference purchases, audit and one
diagnosis per reference. Fixed landmarks won among the three comparators
on every panel. The last column gives the number of additional reference
cells bought when checking decisions, already included in live.

| Seed | Half lengths | Starts | Depth | Live | Fixed | Complete | Lazy | Audit |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 993101 | 128 | 256 | 8 | 10,765 | 13,300 | 34,816 | 25,082 | 814 |
| 993102 | 256 | 512 | 9 | 31,373 | 37,328 | 135,680 | 94,448 | 2,054 |
| 993201 | 32 × 16 | 2,048 | 11 | 50,143 | 54,596 | 120,832 | 106,648 | 576 |
| 993202 | 64 × 8 | 2,048 | 11 | 52,685 | 58,879 | 169,984 | 147,328 | 785 |
| 993301 | 8 × 8 × 8 | 4,096 | 12 | 100,384 | 100,384 | 147,456 | 141,408 | 0 |
| 993302 | 8 × 8 × 4 | 2,048 | 11 | 46,848 | 46,848 | 63,488 | 62,464 | 0 |
| Total | | 11,008 | | 292,198 | 311,335 | 672,256 | 577,378 | 4,229 |

There were 548,864 possible reference cells. The learner paid for 159,009
before checking the paths. Of its 389,855 predictions, 385,626 remained
unbought after the audit. The ledger charges the entire 928-reading lesson
on each panel, or 5,568 in all, plus 163,238 reference purchases and
123,392 deployment calls. All caps held. The meter checks restoration of
a two-byte loan after each actual reading. The packet occupies 1,536 bytes.
Serialized live workspace peaked at 194,291 bytes across panels and trees
at 63,069 bytes separately. These are JSON sizes, not process memory.
Recording took about 8.66 CPU seconds including controls and grading.
Live, fixed, complete and lazy accounted for approximately 0.62, 0.62,
0.90 and 1.37 seconds. The sign control, raw, single group and removals
used 0.61, 1.19, 0.77 and 2.46 seconds. No speed claim.

The savings against fixed were 8,490, 10,647 and 0 by stratum. The last
pair already exhibited all h−1 changes per folded axis in its initial 96
rows. Once all changes are individually located the partition cannot
refine. Further landmarks have nothing left to separate. Flipping
alternating columns preserved cost on all six. Bypassing the feature
cost 660,234 with 580 incorrect predictions and 488 detected conflicts.
Forcing one group cost 547,610 including fallback to full measurement.

Individually skipping each landmark refresh while permitting later ones
increased purchases in eight of 21 cases. In panel order the positive
increments were (779, 203), (1,192, 2,360), (130, 758) and (189, 1,009).
Each of the 21 resulting trees matched the live tree byte for byte.
No refresh was individually necessary for accurate diagnosis. The longest
chain of refreshes indispensable to accuracy here is **zero**. The
doubling schedule was supplied. Counting iterations as newly invented
capabilities would overstate the result.

## A conditional invariant found after scoring

I derived this check separately. It was never available to the learner.
Assume a complete Cartesian product of rings with 2h positions per ring
and one column for each of its h distinct half-circle cuts up to sign.
Allow arbitrary permutations and column signs. With these assumptions
the paid readings **before** the final audit force every predicted value.

1. For three different cuts on one ring, walk around the ring. Each bit
   changes twice, at antipodal edges. The first half flips each bit once,
   the second repeats the order. The six distinct signatures pair up
   under simultaneous complement. Relative to any one bit the other two
   therefore visit exactly three corners of a binary square. A triple
   across factors visits all four relative corners on the full product.
   In the two-plus-one case the two distinct cuts realize all four raw
   pairs and the third bit is independent.
2. A fourth witnessed corner excludes membership in a common factor.
   Three witnessed corners alone cannot establish membership. Enumerate
   all multisets with product of 2h equal to the row count and sum of h
   equal to the column count. Each 2h must be a power of two on these
   panels. Enumerate unordered column partitions with those sizes, pruning
   only triples ruled out by measured corners and pairs lacking enough
   compatible partners. Each panel had exactly one survivor. For example,
   4,096 rows and 24 columns admit multiple size lists before this test.
3. In each certified group an anchor column is paid on every row. For
   each other pair take XOR with that anchor. Once three corners have
   witnesses, the missing pair (u,v) is forbidden on every row. Where
   the first relative bit equals u, the other must equal 1−v. Undo XOR.
   Apply all such deductions simultaneously and repeat. Every newly
   derived cell is true in every model consistent with the prior readings.
   A surviving ambiguity would leave a cell unproved.

| Seed | Forced on pass one | Additional on pass two | Unresolved |
|---|---:|---:|---:|
| 993101 | 25,637 | 156 | 0 |
| 993102 | 107,055 | 234 | 0 |
| 993201 | 72,193 | 0 | 0 |
| 993202 | 119,012 | 0 | 0 |
| 993301 | 48,000 | 0 | 0 |
| 993302 | 17,568 | 0 | 0 |

[The checker](meridian_limits.py) masks out all later purchases before
deduction. It compares against the learned groups and generator only
after closure. These 390 second-pass cells measure the depth of this
specific local inference procedure. A more powerful rule could infer them
directly. [Lean](Meridian.lean) checked exclusion, forced complement,
decoding and chaining given the premises. FormalGen rejected a changed
conclusion under the statement lock. The ring argument, enumeration and
Python implementation remain outside the Lean proof.

## What still holds when the geometry is wrong

A stable deployment matching a reference follows its paid path regardless
of any unmeasured cell. The checker traces every path using only audited
bits. A binary tree of depth d has at most 2^d leaves. Each panel reached
that lower bound with every leaf at exactly log₂ N. Under a convention
requiring a paid label for every reference on its path, these trees need
123,392 reference labels in total. The live strategy bought 39,846 more
reference cells than those labels. This difference is an upper bound on
possible savings in those purchases, not a guarantee of attainability.

On 993101, flipping unbought cell (32,3) changed the map while preserving
the entire calibration trace and tree. Flipping (32,43) instead caused a
contradiction in the audit. Diagnosis remained exact with depth nine.
Duplicating a reference led to refusal. Correct decisions therefore
cannot validate the assumed family. Without restrictions on defects,
every unexamined cell is a possible hiding place for a single error.

The next question is whether the learner can **choose which assumption
to challenge**, using competing explanations that recommend different
actions. Test this on fresh systems where a cheap independent observation
can expose a shared defect. Give a direct decision-only strategy the
same observation. Require a new capability whose removal changes an
external decision even after replanning. More sampling schedules on
these rings would not answer that question.

## Replay

From this directory run

```sh
python3 -B -W error audit_meridian.py check
python3 -B -W error meridian_limits.py
python3 -B -W error meridian_proof.py
```

[Stream and controls](meridian_stream.jsonl) · [Pairs](meridian_pairs.json) ·
[Learner](meridian.py) · [Grader](audit_meridian.py) · [Lock check](meridian_proof.py)
