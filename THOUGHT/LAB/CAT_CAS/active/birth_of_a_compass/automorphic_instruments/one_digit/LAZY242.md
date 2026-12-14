# Finding islands before the full wave estimates exist

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh lazy242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover islands of possible probe 7 conflicts without ordering the estimates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds

**The Compass recovered all ten islands and thirteen isolated levels
from every start without sorting by contrast.** A complete walk requested
94 to 96 of 304 signed samples. Only two levels needed all four. The
first confirmed link appeared as early as the ninth sample. Certifying
a *whole* nontrivial island from a cold start still required at least
one piece of information from every level.

![Arrival 65 joins two previously separate islands](LAZY242.png)

This is a retrospective replay on the same 43 older and 33 Study 242
numerical Picard candidates as [the sorted walk](HOP242.md). The roles
remain fixed in all arrival orders. No new bands, refits, gas synthesis
or external forms were used. The existing reader and prior studies are
unchanged. An island is a connected component of the **possible**
probe 7 conflicts under the wider [wave screen](MERA242.md).
A common triple requires at least one Study 242 member and a maximum
spread of **0.088300495313** in estimated prime contrast. The smaller
0.0480004953 limit applies to reported gas centers later in the pipeline.

## What can the observer do first?

The [reader](partial242.py) requests individual signed amplitudes at
height r/14, starting with the strongest site of the known mode. It
bounds the four-site estimate from what it has read. The
[walker](compass_lazy.py) expands from an anchor using triples that
qualify for every value in their intervals. If a triple could still
cross out of this group, it buys another sample at an uncertain extreme.
When no possible triple crosses, the group is complete. The next
unvisited ID becomes an anchor. Walking from island to island means
restarting after a certified separation. No edge connects two islands.

| Question | Result on this archive |
|---|---|
| Can it find a link before seeing every level? | 57 of 63 participating starts had a confirmed triple after 9 to 73 samples, median 33. |
| Can it close a cold query early? | Four older isolates were proved after 34 reads each. No Study 242 row could join the seed. |
| Can it close a nontrivial island cold? | All 63 starts touched 76 levels, using 76 to 82 scalar readings, median 77. |
| Can it jump directly to one island later? | With the one-site directory, a nontrivial query consulted 4 to 16 saved intervals and took 0 to 6 additional samples, median 1. |
| Can it walk every island? | All 76 starts in each mode produced the exact reference components in the expected cyclic ID order. |

The **directory** costs 76 first-site reads once. It places each
interval into every cell of width D it intersects. A search checks
those cells and the adjacent ones. Any two estimates within D must
occupy the same or neighboring cells. For example, the query at
r = 43.067165649 recovered its 11 levels from 16 stored intervals and
zero further samples. Directory costs are included in full tour totals.
The per-query medians above assume only the initial directory is shared.

For the walk starting with the first catalogue level, 66 levels took
one sample, three took two, five took three and two took four. The
total was 95, **68.75% fewer samples** than 304. The [gas replay](lazy242.py)
processed each island as it arrived. In both nominal and stress runs it
matched all 66 measured window candidates, 40 full checks, 30 signed
warnings, repair choices and 14 actual ties at the previous 1,356 gas
scalars. Gas and wave samples are different measurements.

## Online insertion

Neon's streaming proposal works with one change. **Reconsider the
triples containing the arrival.** Only those triples can be new.
Each qualifying triple joins the newcomer to the existing components
of its other two members. Once every possible triple leads only to
components already reached by definite triples, stop. Old components
can merge but cannot split on insertion. The [stream](stream242.py)
maintains an unsorted index of the intervals as they arrive.

* In spectral order, the first two nontrivial components appeared
  after arrivals 46 and 47. The 65th, r = 48.994978215, joined groups
  of four and three into eight. That update examined six earlier
  intervals and needed just one scalar from the new level. Maintaining
  a correct answer at **every** arrival used 109 samples.
* All 11,704 prefixes matched an independent rebuild from the restricted
  archive. The 154 orders comprise chronological, reverse, 76 seeded
  shuffles, and each level placed last once. These are repeated tests of
  the same levels. The median update examined three previous intervals
  and took one new sample. No update required measurements from more
  than three previous levels.
* A control repaired just the two adjacent cuts in exact contrast order.
  It would have left a stale cut on 14 chronological arrivals and 18 of
  the 76 final insertions. The control started every step with the
  correct previous partition. At arrival 48, the new x = 1.283196048
  joined two earlier rows at 1.221793242 and 1.237031315. The gap
  **between the two older rows** changed status even though insertion
  occurred to their right.

A certified prefix is a claim about the levels already seen. Arrival
65 shows why that claim cannot guarantee the final partition.

## What transferred from the new hopper?

The [Gen-4 rolling hopper](../../../c_wall_1_stconn/moonshot_core/candidates/cand_stconn_eigen_buddy_gen4_distilled.py)
at `fe49aa39d` starts from a graph service providing degrees and indexed
neighbors. Its second phase restarts from reachable anchors. Its
third phase can still scan every vertex. The [comparison](gen4_242.py)
ran that solver unchanged with an on-demand service answering exact
neighbor requests from the same partial wave bounds. Each trial started
fresh. For every ID i the two targets were i + 1 and i + 43 modulo 76.

| Pair result | Gen-4 correct | Neighbor lists requested | Gen-4 wave samples | Compass cold samples |
|---|---:|---:|---:|---:|
| Connected | 13/13 | 3–13 | 76–92, median 83 | 76–82, median 77 |
| Disconnected | 139/139 | 76 each | 125–128, median 127 | 34–82, median 77 |

The Compass answered by finding the source component, without resolving
every internal edge. Gen-4's service cached each requested neighbor list
per trial, charging the scalar inputs to construct it. Its fallback
ended up demanding the whole graph on every negative trial. These are
pair queries on this undirected archive, outside the Wall 1 benchmark.
The experiment measures input requests, with no inference about time,
bit complexity, the accuracy of other graph families, or the causal
benefit of the catalytic register.

## Why a single reading can be enough

Let q be the packed four-vector divided by 100,000 and b the predicted
odd mode from the [previous estimator](mera242.py). Write
$q=bz/2+u$, with $u$ perpendicular to $b$. The full estimate rounds
$z=2b^Tq/\|b\|^2$ to nine places. Use the earlier conditional residual
model $\|u\|\le \epsilon\|q\|+\delta$ with $\epsilon=0.0016$ and
$\delta=(1+\epsilon)10^{-5}$. This allows four independent half-tick
rounding errors. On grading, the largest measured residual ratio was
0.001553 rounded up.

For observed sites S, let $z_S=2b_S^Tq_S/\|b_S\|^2$. Orthogonality
bounds the contribution from u by the length of the masked template
perpendicular to b. The triangle inequality also gives
$(1-\epsilon)\|u\|\le\epsilon\|b\||z|/2+\delta$. Combining them gives

$$|z_S-z|\le
\frac{2\sqrt{1-\|b_S\|^2/\|b\|^2}}{(1-\epsilon)\|b_S\|}
\left(\epsilon\|b\||z|/2+\delta\right).$$

Solve the two linear inequalities on the positive branch. Include
rounding and numerical padding. The sites are requested in decreasing
order of absolute template weight, independent of the observations.
All 304 prefixes enclosed their archived estimates. Every first-site
lower bound cleared half the common width, permitting the mirror fold.
These are numerical checks with a conditional residual ceiling. A proof
of a uniform envelope for other spectral positions remains open.

## What cannot be skipped under that model?

The observer gets level IDs, spectral seeds and the 43/33 labels.
It can ask for one of four scalar amplitudes. The error model constrains
each row separately. Two tests after sealing the answers bound what a
zero-error observer must read on this instance.

1. **An untouched outsider can join.** Take any qualifying triple in
   an island. Keep a pair containing a Study 242 member. Give an unseen
   outside row the pure leading mode at their midpoint and round it at
   the four sites. All 697 island/outsider choices admitted that extra
   link. This changes membership without changing any other row.
2. **Two rows require every site.** The levels at r = 44.133299520 and
   48.471287568 are separated in x by 0.088217241, just 0.000083254313
   inside the cutoff. For each of their eight individual samples we
   found an alteration of that sample alone that obeyed the residual
   ceiling and isolated the first level. The [ledger](lazy242.json)
   records the changes. Leaving that sample unread gives identical
   observations on two different partitions.

Thus a complete cold walk under these assumptions requires at least
**76 + 2 × 3 = 82 samples**. We have no proof that 82 suffice. The
counterexamples are possible sensor vectors in the declared model.
They establish neither the existence of different Picard eigenforms at
the same r nor the failure of every possible predictor using r.

## Audit and replay

The [byte addresses](offset242.json) are an offline storage adapter.
[Creating them](offset242.py) scans the existing JSON once and keeps
only seeds, byte positions and lengths. The selector receives none
of the storage metadata. At query time the service reads only the
requested scalar bytes. No file layout, graph, gas, precise contrasts
or warning labels enter the decisions. The wave tours and stream logs
were hashed before reference access within each replay. Grading and
integrity checks read the full archive separately.

The walker borrows the old/new label column to mark processed rows
and restores its SHA-256 on return or interruption. The interval cache,
index and audit output cost additional space. This is a measurement
saving on fitted packets. It excludes the cost of generating them and
does not establish a memory advantage. The [test suite](test_lazy242.py)
includes 3,110 small inputs, early exit at nine samples, an indexed
query that denies every extra read, and independent counterfactual checks.

Use the [242 environment](SPATIAL242.md) in this directory. The
[stream ledger](stream242.json) includes the full chronological log
and statistics for the 154 replay orders.

~~~bash
bash ../compass_cpu.sh offset242.py --check
bash ../compass_cpu.sh lazy242.py --check
bash ../compass_cpu.sh stream242.py --check
bash ../compass_cpu.sh figure_lazy242.py --check
bash ../compass_cpu.sh -m unittest -q test_lazy242 test_hop242 test_window
~~~

carrier: catalytic_tape
geometry: intervals enclosing partial projections of signed wave observations
tape-native loop: mark availability in the label column, resolve components, restore and verify
repro: bash ../compass_cpu.sh lazy242.py --check
hardware dependency: none
