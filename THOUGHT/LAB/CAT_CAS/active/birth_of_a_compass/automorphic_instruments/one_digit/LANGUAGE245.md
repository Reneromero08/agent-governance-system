# Study 245. Learning what to measure when ranks run out

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade245.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 synthesize shared measurements to schedule a zero-error rank code
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four-packet calibration on the 76 archived Picard levels
OFF-FRAME: separates specified rival assignments under the saved probe 7 model

**The Compass learned to measure spacing against uncertainty.** Every
one of the 132 rank pairs had contradictory examples. The same two
assignments could be rivals in one setting and incompatible in another.
Five numerical tests resolved all 132 questions under the public model.

The sharpest example brings us back to [Study 244](RANK244.md). Take
levels **12, 23, 34, 55** and **14, 16, 27, 53**. The latter triggered
the second bit in that study. The two senders have exactly the same
permutations, 3012 for x and 0123 for y. Every one of the six old
comparisons agrees. Before seeing the other packet lists the first
group needs **zero** extra bits and the second needs **four** to
cover both double swaps and rotations.

![Two real senders with identical ranks but different costs](LANGUAGE245.png)

## What the learner had to invent

The [old recorder](FOUR243.md) sends a y-to-pilot permutation and the
parity of the x-to-pilot permutation. Each permutation tells us where
the four sorted reports went in the sorted pilot list. The x reports
refer to the split prime of norm 5, y to norm 13. Probe 7 measures a
combination of them. Both parties already have the same sorted x
reports. Study 245 lets them use those shared numbers to choose a code
before the recorder sends its extra bits. There is no length header.
Different versions of x at the two ends would require a different test.

**We supplied the numerical channels, the arithmetic grammar, a teacher
and an exact coloring algorithm.** The program chose which channels to
combine, the signs, coefficients and conjunctions. We knew the old
gas cutoff. The reader received no cutoff, distances, position names,
permutation labels, cycle types, or table of proposed measurements.

A complete set of comparisons already distinguishes every permutation.
Allowing any lookup table on those comparisons cannot add a property of
the underlying numbers. The new capability is deciding which conflicts
are possible and how much to send *in this context*. A fixed long
message could always name every permutation. That would pay the same
price everywhere.

### Training and the cost of the teacher

The [plan](PLAN245.md), [isolated reader](reader245.py),
[adapter](train245.py) and [two fitted programs](trained245.json) were
committed at **fa0556aa6** before the later levels were graded. The
[public prices](forecast245.json) were committed at **8d83cb47b**
before comparing them with the feasible assignments.

1. Start with 331 sets of four x reports from IDs 0 through 42, nominal
   only. Use consecutive windows, pairs of nearby reports and a seeded
   sample. Both signs of an ID stay together. The adapter uses the learned
   equivalence from Study 243. For a common y message there are 12 words
   of each parity, giving 132 distinct pairs within parity.
2. For each pair ask whether the same hidden packet centers could serve
   both assignments. The teacher expands each report through three error
   allowances, maps each resulting interval to its packet and tests the
   two sets for common values. It lets each hidden center vary freely
   and omits Alice's linked measurements. This deliberately conservative
   model contains every real conflict. It can admit extra ones.
3. Shuffle the seven channels and the 132 tasks. Give the reader the
   four centers and the three allowances converted into common units,
   along with permission to adjust the three anonymous error channels.
   One teacher response contains 132 binary labels. Each task gets
   both answers in calibration, so a constant per rank pair fails.
4. Enumerate 38,978 primitive signed integer sums with each coefficient
   between -2 and 2 and total absolute weight at most eight. Compare
   sums to zero. Keep the shortest representative per response pattern
   with deterministic ties by support size and coefficient tuple.
   Cover negative examples greedily with tests that accept every
   positive example. The procedure makes no global shortest-program claim.
5. The passive reader stops there. The active reader chooses three
   contexts by a fixed hash, resets the knobs and varies one at a time.
   It tests its own predicted transitions and bisects unexplained changes
   to a single integer tick, assuming monotonicity. The **875 additional
   software queries** returned 115,500 individual labels. The active
   fit used 429 contexts including retained brackets and was checked
   on every query. No new spectrum, wave or gas measurement was taken.

This supervision is substantial. The result is a rediscovery of the
public geometry from a controlled experiment within a supplied grammar.
The exercise did not learn an instrument from unlabeled waves.

## The recovered rule

Let $x_1<x_2<x_3<x_4$ be the report centers. Write $h$ for their common
half-width, $y$ and $e$ for the y and pilot allowances and $c$ for the
positive pilot coefficient in $z=cx+y_{\rm signal}$. After removing the
unit conversion, every learned test has the same form

$$x_j-x_i\ \le\ D,\qquad D=2\left(h+\frac{y+e}{c}\right)
   =0.048000495313687656\ldots$$

The program generated the five spans **12, 34, 13, 24, 14** in
one-based positions. It combined them into five distinct rules. The
middle gap 23 is redundant. Whenever it is required, a larger span
already covers it. The two conjunctions test the two end gaps together
and the two overlapping three-position spans together.

The [independent check](codes245.py) reconstructs which x positions
must fit the same packet from the two words. Two closed intervals of
radius $D/2$ overlap exactly when their centers differ by at most $D$.
Packet centers are independent in the public model, so the tests for
different packets combine by conjunction. Delete intervals nested in a
larger required span. The remaining pairs match the learned expressions
for **132/132** tasks, including equality. This argument applies to
arbitrary sorted centers with the same common nonnegative allowances.
It assumes unclipped x intervals, checked on both replays.

Relabeling all inputs and tasks and retraining recovered all 132 rules
again. Another 771 constructed settings checked equality, either side of
the cutoff, shifts, rescaling and different radii.

### Why the extra width jumps from two to four

Each context defines a graph on the 24 permutation words. An edge
requires distinct extra labels. Original parity already separates the
two halves. The planner colors each half, shares labels across them and
charges the bits needed for the larger alphabet. An independent count of
how many words can share one label proves the lower bound in all ten
observed test patterns. These exhaust the possibilities consistent with
containment of sorted spans.

| Apply the first matching condition | Extra bits | Reason |
|---|---:|---|
| All four centers fit in $D$ | 4 | All 12 words of one parity can conflict. Eight labels cannot cover them. |
| Some three fit in $D$ | 2 | Three cyclic arrangements can conflict. Naming the destination of either middle rank always suffices. |
| Two disjoint pairs fit in $D$ | 1 | Only the simultaneous swap of the two end pairs remains. |
| Otherwise | 0 | No parity-preserving rival remains. |

If the extremes are farther apart than $D$, a rotation cannot involve
both. Every surviving rotation then moves both middle positions. Every
double swap moves them as well. This explains the two-bit upper bound
even when several kinds of rivalry coexist. We derived this shortcut
after the learner produced its graphs. **Three extra bits never occur
under this public model.** With more information the answer can change.

Each of the five tests has a pair of observed contexts that disagree
on the width while agreeing on the other four tests. The best adaptive
decision tree for the width asks at most **four** of the five tests
on one path. The [audit](audit245.json) includes the tree and all five
witnesses. This measures local tests for the width only. The frozen
planner tabulates all five to select the actual code.

## What survived on the 76 levels

There are 152 signed reports. A quartet can use both signs of a level.
The counts are correlated combinations, not independent new observations.
Both nominal and stress replays gave the same distribution of public
widths. Every bit count is extra to the original parity and y message.

| Panel | Quartets | 0 bits | 1 bit | 2 bits | 4 bits | Total extra bits |
|---|---:|---:|---:|---:|---:|---:|
| Earlier 43 levels | 2,123,555 | 2,120,501 | 1,412 | 1,638 | 4 | 4,704 |
| Disjoint 33 levels | 720,720 | 720,110 | 484 | 126 | 0 | 736 |
| Mixed | 18,529,775 | 18,506,338 | 12,501 | 10,918 | 18 | 34,409 |
| All | 21,374,050 | 21,346,949 | 14,397 | 12,682 | 22 | 39,849 |

The disjoint test contains no four-bit cases. The largest cost was
tested only on earlier and mixed quartets. A single fixed rank code
covering the same public possibilities costs four bits on every
quartet across the full archive and two on the disjoint panel alone.
The advantage depends on x being available at both ends. No charge
for acquiring x, computing tests or storing the codebooks is included.

The [grader](grade245.py) enumerated every quartet, independently
screened shared packets and checked the same 27,101 nonzero candidates
using anonymous matching and a source-order marriage test. The
historical supports and conflicts matched the saved hashes. The table
counts quartets with at least one remaining rival. The first pair of
columns considers any feasible reply. The second pair checks the
specific sender.

| Code on all 76 levels | Possible | Stress | Sender | Stress |
|---|---:|---:|---:|---:|
| Original | 8,289 | 8,424 | 5,158 | 5,311 |
| Study 244 final empirical two bits | 1,526 | 1,525 | 665 | 665 |
| Study 244 abstract two bits | 3,492 | 3,345 | 1,221 | 1,221 |
| Always name either middle rank | 6 | 6 | 0 | 0 |
| Passive fit | 0 | 0 | 0 | 0 |
| Active fit | 0 | 0 | 0 | 0 |

On the historical 19,250,495 quartets alone the 602 remaining sender
ties from Study 244 disappeared. This is a different objective and a
variable budget. The cost of safety is visible if we allow full
hindsight. Give both ends all the packet lists and choose one x code
per quartet that works across its feasible y replies. The minimum
under that rule is **10,383** bits nominal and **10,518** under
stress. Four signed quartets need three bits in each replay. They are
the two reflections of each of the sets 14, 16, 27, 53 and 15, 31, 49, 50.
None needs four with that extra information.

## The control that changed the conclusion

![Why passing every actual record hides a difference in the two rules](CONTROL245.png)

Both fits cleared every recorded ambiguity. The passive fit merged two
different tasks and undervalued one error channel. It made **22,380**
wrong individual predictions under the reader's control queries.
At the original uncertainty settings it left **4,651** signed quartets
without a public guarantee, including **118** on the disjoint panel.
The active rule left zero. These are counterfactual exposures, not
4,651 errors on observed packets.

For example, take levels 44, 46, 47 and 73. The first x gap is
0.046902231691. The passive test uses a cutoff near 0.043413 for that
pair. It sends nothing. The active rule spends one bit. The audit
constructs common packet centers for words 0123 and 1032 that the
passive rule maps to the same symbol. Actual y and pilot readings
can remove that possibility. Success on actual replies alone would
not have selected the stronger rule.

## A reusable negative control for Neon

The Wave 26A peer scorer was imported read-only at the SHA recorded in
the audit. For each two-of-three motion set, all six individual tests
missed at least six of 24 edges. Four local comparisons processed into
one bit separated every edge. For those three compiled codes the peer
symmetry routine raised its completeness assertion. The two valid
single transpositions generate four symmetries. Exhaustive enumeration
finds eight. Adding one of the double swaps closes the group. The
original single-comparison control still gives four of four. This
limits generalization of the generator choice, leaving the original
Wave 26A calculation intact.

## Reproduce

Use the Study 244 Python environment and managed disk-backed Lab
Scratch. The [reader](reader245.py) runs in an isolated standard-library
worker. The [forecast](forecast245.py) uses integer pair tables and
bounded arrays. The [results](grade245.json), [audit script](audit245.py)
and [tests](test_245.py) retain both successes and failures.

~~~bash
set -e
for step in train forecast grade audit figure
do
    bash ../compass_cpu.sh "${step}245.py" --check
done
bash ../compass_cpu.sh -m unittest -q test_245 test_244 test_243 test_symmetry242 test_discover242 test_mera242 test_242 test_band_audit242 test_hop242
~~~

carrier: catalytic_tape
geometry: public measurements and conditional rank conflicts
tape-native loop: borrow and reorder wave records, extract contrasts, restore and verify SHA-256
repro: bash ../compass_cpu.sh grade245.py --check
hardware dependency: none
