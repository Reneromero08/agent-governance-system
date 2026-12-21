# A pattern that works again when the points become pairs

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_motifs.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning portable action patterns from incompatible movements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible switchboards, no hardware claim

Research-Gate: diagnostic finite synthesis, tied coverage and a representation counterexample

[Persistent goal](GROWTH_TEST.md) · [Protocol](MOTIFS_TEST.md) 8af63de21
· [Learner](motifs.py) and [grader](audit_motifs.py) 2af80fa94 ·
[All trials](motifs_stream.jsonl) · [Transfer and limits](motif_limits.py)

Run `python3 -B audit_motifs.py check` and `python3 -B motif_limits.py`
here with NumPy. The first reproduces the entire stream byte for byte.
The second checks old programs against new boards and verifies separate
post-score counterexamples. Historical numbers refer to [Kindling](kindling.md)
and appear in the ledger's historical field.

**Nine of 48 fresh boards reached full control, including nine of
the 13 physically reachable boards.** Six were solved by the old
fixed-direction method. The new learner discovered programs on the
other three. My prescribed three-cycle method solved those same three.
Cross-board memory reduced the work of abstract composition. Erasing
it left every program unchanged.

## From measurements to a new action description

A calibration walk from zero measures each quadratic switch on a scrambled
binary register. During deployment the start is unknown and no sensor
is available. Each requested program must apply the same register change
at every start. Once a board has a full fit, the learner checks whether
all states are reachable and attempts the old fixed-direction closure.
It can also detect when a known derivation exceeded the word budget.

For unresolved directions it mines the measured walk for programs that
move only a few points. Powers can extinguish short cycles simultaneously.
Comparing two orders of interacting actions can leave only a small
residual permutation. The miner considered at most 2,048 reduced walk
sections per board, powers determined by cycle lengths, and 8,192
commutators among at most 256 shortlisted effects. It retained one
shortest observed example per cycle signature on up to six moved points.

The new description discards the original addresses and keeps cycle
lengths. Within a small anonymous workspace the learner composes copies
of each observed pattern with different names. Partial results of the
same cycle type have the same available continuations up to renaming,
since the menu includes every renaming. Therefore a single representative
per type suffices for this local search. This argument does **not**
apply to transport on the real board. There, only renamings produced by
real pulse sequences are allowed. The learner searches from both ends,
transports each required copy, verifies its effect and checks the
complete program. At most four candidate signatures were attempted per
missing direction. All issued words passed independent replay on every
start, forward validation from zero and reversal.

I supplied the fallback trigger, mining operations, cycle equivalence,
composition search, transport algorithm and budgets. The learner chose
the actual words, local identities, placements and substitutions.
It was not shown the earlier three-cycle solution. It did not invent
the idea of using permutations or decide to enlarge its own grammar.
One persistent memory of abstract recipes spans the stream. The physical
model is acquired afresh on each board.

## What transferred

Fresh board 0 produced the word 1 0 1 0 exchanging two pairs. The
learner discovered that this effect already matches a portion of the
goal. It learned a second useful identity on anonymous points by
combining two three-cycles. Read left to right,

    (1 2 3) followed by (0 1 2) produces (0 1)(2 3).

This rule was generated on board 0 and first deployed on board 29.
There the preferred two-swap pattern failed transport for direction 2.
The learner also failed with two simultaneous three-cycles and with a
five-cycle before switching to the single three-cycle rule. It built
a 1,436-pulse program that translated every one of the 64 states.
The record contains 53 distinct calibration starts visited on that board.

Across the fresh stream, nine delivered programs used an abstract rule
previously delivered on another board. Replaying the earlier physical
program unchanged succeeded zero times. All nine old words used valid
switch names. For the eleven later historical cases the same check
gave 29 transferred programs and zero successes by direct old-word
replay. This is transfer of a recipe. A fresh cache found every recipe
again. Moreover, withholding the winning signature for the first
rescued direction still allowed another solution on all three fresh
and all six historical rescues. **No necessary successive learning
link was established by these interventions.**

## Results and costs

| Fresh outcome | Boards |
|---|---:|
| Full control with fixed directions | 6 |
| Full control after extension | 3 |
| Reachable, still incomplete | 4 |
| Fitted, some starts unreachable | 21 |
| Calibration exhausted, also unreachable in truth | 14 |

The three additional boards were 0, 14 and 29. The four reachable
misses were all eight-bit systems. On the eleven old reachable misses
the learner completed 10, 21, 37, 41, 43 and 45. It still missed 12,
33, 67, 69 and 72. No old outcome was changed. The prescribed method
here uses the same mined candidates and transport budget as the learner,
not the unlimited existence argument from Kindling.

| Work on missing directions | Fresh learned | Fresh prescribed | Historical learned | Historical prescribed |
|---|---:|---:|---:|---:|
| Programs delivered | 13 | 13 | 29 | 29 |
| Pulses for one use each | 5,450 | 9,918 | 15,128 | 27,142 |
| Transport expansions | 502,737 | 221,785 | 441,433 | 139,318 |
| Bounded transport misses | 95 | 24 | 97 | 16 |
| Global search cap reports | 2 | 0 | 0 | 0 |

The learned fresh programs used 12 two-swap patterns and one single
three-cycle. They passed 496 start and word tests including 74 on starts
unvisited during calibration. The historical programs passed 1,472
including 276 unvisited. No overlength output was issued. Orbit misses
include exhausted frontiers and per-search caps. They do not generally
prove impossibility.

Fresh walks cost 1,416,574 forward readings, of which 1,400,000 came
from the fourteen unsuccessful calibrations. Historical walks cost
4,707. The fixed method supplied 40 fresh programs costing 19,053
pulses and seven historical programs costing 2,850. Each forward reading
and validation pulse has one undo. With the learned arm the total fresh
calibration and validation cost was 2,882,154 moves. A deployment of
each fresh fixed and newly learned program once costs another 24,503
forward pulses. Costs include partial boards. The independent cold
replay duplicates the live validation costs. The signature deletions
validated another 1,866 and 5,258 forward pulses respectively.

Mining processed 10,668 fresh sections, 64,312 powers and 57,344
commutators, and 16,543, 86,104 and 90,112 respectively on historical
cases. Caching reduced local product tests from 13,800 to 2,424 on
fresh boards and from 20,964 to zero on historical boards. The
prescribed rule needs no local product search. Across all cases the
miner retained at most 526,087 candidate pulse symbols, the earlier
closure up to 293,042 symbols and the learned transport index up to
199,394 forward nodes per board. These are logical costs. Undo used
at most 100,000 pulse names per trip.

Recording took 30.60 s elapsed and 30.57 s CPU. Walk and initial
analysis used 1.57 and 0.30 s CPU. Mining used 7.64 s. Learned, cold
and prescribed compilation with checks used 8.53, 8.87 and 2.45 s,
and transfer and deletion another 1.17 s. Byte replay took 28.96 s
elapsed and 28.95 s CPU. Process high-water RSS was 420,704 and
165,272 KiB respectively. The limits script is separate. Shorter
deployment came at greater search cost. Stop local tuning on this stream.

## After scoring, two different walls

**A commuting symmetry changes what counts as a point.** On fresh
board 38 the sole mined pattern moves each affected state x to x XOR
80. Every switch commutes with that translation. Hence every transported
copy still acts only inside the same pairs. Even arbitrary products of
such copies cannot supply the missing mask 10. The identical argument
on historical board 33 gives preserved mask 32 and missing masks 47,
7 and 9. This obstruction concerns the mined copies, not all programs.

Historical board 12 gave a sharper counterexample. Every pulse commutes
with translation by 5, so its sixteen states fall into eight pairs.
The two mined actions descend to identity and a three-cycle on these
pairs. All their conjugates and products induce even permutations on
the pairs. A local portion of the requested translation outside the
pairs must be a union of whole pairs. Exchanging just two pairs would
be odd on the quotient. Consequently a nonempty local portion needs
at least **four pairs, or eight physical points**. The six-point
workspace excludes it, regardless of the search budget.

I supplied the change to pair coordinates after scoring. The proof
script verifies the symmetry and finds a set of eight representatives
closed under the three remaining switches. Their action on the other
eight is identical by symmetry. The paired three-cycle now looks like
an ordinary three-cycle. Using **the learner's unchanged recipe from
board 29** and its transport code took 90 expansions and gave words of
length 68, 68 and 62. The independently checked words work on all 16
states, alongside the prior 48-pulse program. This is an analyst-assisted
repair. It was never fed back to the frozen learner.

**A small support can impose a large copy cost.** Suppose the goal
on N points is a perfect matching. Let a transported factor move k
points and contain t transpositions. If both ends of a requested swap
are touched exactly once in the whole product, their unique touch
must be at the same step. Otherwise one of the two transfers is too
late. That step has to transpose them. There can be at most N/2 plus
the sum of the t values singly touched points. Every other point is
touched at least twice. Therefore

    sum over factors of (k + t) ≥ 3N/2.

This gives at least N/2 copies for single three-cycles and N/4 for
double swaps. For mixed seed libraries, multiply the right hand side
by the smallest seed price divided by k+t, then round up. Even before
adding any relabeling expense, the expanded seed costs on 40, 44 and
46 were at least 4,608, 5,530 and 5,530 pulses. This is a bound on
copy accounting only. Adjacent cancellations can shorten the final
word below it. The script checks that caveat explicitly.

The open problem is to let the learner find a symmetry from its own
failed placements, change what it calls a point and transport the
existing rule back, with proofs of consistency and all costs charged.
