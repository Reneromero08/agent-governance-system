# What should the Compass remember?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_frequency.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 price frequency evidence for a single complete measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite histories on a three-action cube

**The same set of possibilities can call for opposite experiments.** On draw
five, two observers have exactly the same 39 possible worlds. Both
can buy the same missing measurement. For one observer the best choice
is to buy it now. For the other the best choice is to wait. One earlier
reading occurred an extra time.

Two histories can also give every cube vertex the same count,
yet change which worlds remain possible
and reverse the decision. In this game the reader can keep the
surviving family and six counters, then discard the order of all
earlier readings. The clock and current offer are public.

## One purchase

A box contains four distinct cards drawn from the eight three-bit
profiles. A bit says whether an action is perfect. The partner needs
a third action exactly when the box contains all three singleton
cards, `100`, `010` and `001`. Five of the 70 boxes qualify.

Draw one card uniformly with replacement, hiding a uniformly chosen
bit. Both choices are independent across draws. The other two bits
specify an edge of the cube. After seeing the edge, the reader can
pay to see the missing bit on **one** of 20 draws. It still sees all
later pairs. This costs 41 protected readings, or 287 attempts under
the [earlier independent measurement law](../buying_stability/ONE_USE.md).
An answer requires agreement among all boxes compatible with every
pair and the one full card. Otherwise the reader defers.

| When to spend | All 70 boxes | Upgrade needed | Two actions suffice |
|---|---:|---:|---:|
| First draw | 44.62% | 39.47% | 45.02% |
| Reset weights on survivors | 73.61% | 59.56% | 74.69% |
| Remember the set of edges | 76.19% | 58.71% | 77.53% |
| Optimize using counts | **77.63%** | 59.38% | 79.03% |
| Improve every box over reset | **76.91%** | **60.10%** | 78.20% |
| Scheduler knows the box | 87.71% | 66.13% | 89.37% |

Percentages give the probability of a **certified** answer under
uniform evaluation. The informed scheduler must still buy evidence.
No scheduler gets to use its choice of purchase time as evidence.
The uniform optimum buys on draw 13.84 on average. It certifies
208,322,245,408,915,168,754,730 of 268,363,199,471,323,258,552,320
equally weighted paths, improving 65 boxes and losing on five
compared with reset.

The set reader uses the probability of seeing the previous set in
the given number of draws. It ignores selection from earlier waits
when planning. The evaluation counts actual waits. A better set
policy may exist. The board's [TIME-01 control](../../../../HORMIGUA_MESSAGE_BOARD.md)
also reports a gain over reset with a change of decisions on just
one draw at fixed memory. The numerical gap to reset combines
improvements in reasoning and memory. The next example isolates a
need for memory.

## Two ways to lose the best decision

Write `*` for the hidden bit. In all four histories the next edge
is `00*` and the reader still has its purchase. Percentages include
all later pairs. The wait column assumes the best possible future
choices. These are conditional chances of settling the question.

| Prior four readings, in order | Survivors after offer | Buy now | Wait | Best |
|---|---:|---:|---:|---|
| `0*0 0*0 *00 *00` | 39 | 60.777% | 59.555% | Buy |
| `0*0 0*0 0*0 *00` | 39 | 61.139% | 61.252% | Wait |
| `*00 *00 1*0 *10` | 26 | 63.514% | 65.053% | Wait |
| `*00 0*0 1*0 1*0` | 29 | 66.251% | 66.170% | Buy |

The first two histories have the same previous set, surviving
family, current reading and deadline. Every earlier decision is a
strict wait. Any rule using just that information has to make the
same choice at both nodes, or lose by spending earlier on at least
one path. Even randomizing cannot reach the full optimum. For this
one ordered pair the [recorded lower bound](witness.json) on lost
paths is tiny. The example establishes necessity, without assigning
the entire score difference to counting.

For the last two rows, put one mark at each endpoint of each earlier
edge. Both histories give two marks at `000`, three at `100`,
one at `010` and two at `110`. The marks agree but the edges
can exclude different boxes. The [second example](counters.json)
shows why counts alone also fail.

## What is sufficient

Let S be the set of surviving boxes, h the edge counts and t the
number of earlier draws. A box W outside S has weight zero. A box
inside S offers either one or two endpoints on each observed edge.
For each vertex v let d(v) be the number of earlier edges touching it.
On S the number of hidden paths explaining one ordered history is

```text
L(W) = product over edges e of |W intersect e| ^ h(e)
     = 2 ^ (sum of d(v) over v in W - t).
```

Each edge touches one even and one odd vertex. Each side's four
counts sum to t, so the clock reconstructs the fourth count on
each side. When the next edge arrives, intersect S with the boxes
that meet it and increment the two endpoint counts. The prior,
target, test menu and response law are fixed. The family tells the
reader what it can certify. The weights tell it what a purchase is
worth. A repeated edge can change the latter without removing a box.

We checked every possible histogram before purchase, including ones
the optimum would leave early. For each family, time and six counts,
all histories mapped to the same 12 decisions. This takes
141,120,525 labeled histograms to 93,615,451 distinct summaries.
It does not show that six counters are minimal or that the policy
table itself is small.

## How we computed the optimum

For a new edge e after history h, count successful continuations
for each surviving box and compatible endpoint. After purchasing,
the only remaining task is to collect pairs. A suffix table counts
how many of its raw continuations end in agreement. Sum the endpoint
counts with the earlier weights L(W) to get the buy value.

The wait value is the optimal count for h with one more occurrence
of e. That child already includes the multiplicity of the current
edge. Take the larger value for each public edge and sum. With no
draws remaining and the purchase still unspent, pairs alone leave the two
opposite parity boxes possible. This sets the unspent terminal value
to zero. Buy on ties. Backward induction gives the best expected
score over every timing rule for this fixed law. A randomized choice
is a weighted average of its two alternatives.

The implementation computes 26,048,203 representatives after
permuting the three action labels. A separate forward count
propagates only prefixes that actually waited, reconstructs the
weights from vertex incidences and accounts for every purchase. It
shares the post-purchase suffix table. A literal four-draw check
builds the decision tree from raw outcomes, checking all 22,620
choices and 1,451,520 full paths without this table or symmetry.

## Protecting all 70 boxes

This was an [exploratory follow-up](FLOORS.md) after seeing the
five losses. We tried 16 symmetric weight settings. The selected
rule gives the even box weight 462, the odd box 434 and every
other box 5. It applies these weights to planning only and never
sees the true box. Both parity boxes give exactly one endpoint on
every edge. They disagree on the answer, making the role of the
one revealed endpoint unusually important.

On the original uniform evaluation, this rule improves every
population over reset. The smallest gain is 0.000372 percentage
points on the even box. The overall score is **76.908280%**.
This guarantee concerns the 70 exact rates under the specified law.
It is neither a guarantee on each individual draw nor an out-of-sample
result.

There is also a bound for every other rule meeting these floors.
Write the weights as 5 plus nonnegative bonuses. Such a rule must
earn at least the reset score in bonuses. Subtract that minimum from
the best weighted score and divide by 5 to bound uniform successes.
The result is at most **76.909353%**, less than **0.0011 percentage
points** above the selected policy. The [integer record](protected.json)
keeps the exact fractions. The unrestricted optimum leaves about
0.72 percentage points more room by allowing some boxes to regress.

## Evidence and limits

[Original protocol](PROTOCOL.md) · [Uniform results](frequency.json) ·
[Purchase paths](witness.json) · [Counter audit](counters.json) ·
[Protected results](protected.json) · [Lean statements](Frequency.lean) ·
[Proof audit](proofs.json)

The experiment restores the 1,680 borrowed bytes holding the raw
event table. It makes no claim of a catalytic speedup. Python counts
the paths. Lean checks the incidence identity, equal-likelihood and
support lemmas, the binary choice and sum bounds, both numerical
reversals, the bonus inequality, and the comparison and gap for the
recorded integers. FormalGen audits the source and extracts a locked
skeleton. Direct Lean 4.35.0 checks the file. The Python search and
its translation into these integers remain outside the proof.

Run from this directory with Python, NumPy and Lean 4.35.0 available.
The check verifies pinned inputs, rechecks the kernel and runs the
tests. Replay recomputes the main policies and the first and selected
protected rules. Search additionally replays all trial weights.

```sh
sha256sum --quiet -c SHA256SUMS
python3 -B run_frequency.py check
python3 -B run_frequency.py replay
python3 -B run_frequency.py search
```

## Next step

The controller here receives its cube, response law and objective.
For Q34, give a second observer independently relabeled instruments.
Can it discover a translation using shared readings and use a
transferred memory to choose the right purchase on the four unseen
histories? Compare with direct replay, a scrambled translation and
the two incomplete summaries. Require identical future decisions
and certificates after relabeling. This would test whether the
geometry supports transfer as well as prediction.

carrier: catalytic_tape
geometry: surviving families and vertex incidences on the cube
tape-native loop: borrow, disturb, extract, restore and verify the observation table
repro: python3 -B run_frequency.py check
hardware dependency: none
