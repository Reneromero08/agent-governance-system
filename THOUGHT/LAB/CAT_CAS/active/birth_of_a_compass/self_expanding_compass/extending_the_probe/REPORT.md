# Two corrections and the cost of an exact answer

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use failed price predictions to extend the reader's diagnostic language under a two-question allowance
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software stopping trees under an aggregate price interface

The Compass recovered the exact remaining pair of possible origins
in two questions after shared calibration. On the two larger
trees it issued 61,440 of 61,440 correct minimum prices with
valid adjustments. A hand-built rule produced the same Boolean
functions. A third input to a product and a change to how
products are selected were enough here. Both operations were
in the supplied search space.

**The shorter experiment is still too expensive.** No method
buying even one extra full-population bill on either tree
can pay for that bill through better placement on twelve jobs.
This includes a method that knows all the optimal placements.

## Which mistake justified each change?

The [protocol](PROTOCOL.md) fixed the pilot disclosure, search,
selection and test conditions at `3b68eef7`. The first two edits
ran consecutively with no intervention after an import collision
was fixed at `c9045828`. The [update code](edit_memory.py) used
only the previous development model. Here a successful origin
means recovering its entire class of indistinguishable placements.
There is still one bit the instrument can never see.

* At rank three, the inherited procedure under a two-question
  constraint left 64 of 64 ambiguous. Origins 0 and 16 both
  gave normalized counts 8 and 2. Toggling world 0 would give
  0 versus 1. Of 16 procedures, four solved every case. The
  [first edit](first.holo) reversed the ordering and extended a
  stalled quadratic search. It preferred fewer three-input terms.
* The next process restored that choice from the weights. At
  rank four it left 128 of 256 ambiguous. Origins 242 and 246
  both gave counts 0 and 36. Toggling world 114 would give
  1 versus 0. Only two of the previous four procedures survived.
  The [second edit](next.holo) required each proposed product
  to have a constant effect on pairs in the same direction for
  each live origin. It solved all 256 and reproduced the rank
  three result for that alternative.

The [independent traversal](score_extension.py) verified every
development candidate and both distinguishing examples. Both
edits changed 2,096 entries across eleven tensors, with 1,014
constraints and 2,028 derivative rows per edit. Each encodes a
six-bit instruction with three two-bit readouts relative to the
earlier model. The [older packet](../discovering_a_cost_probe/model.holo)
decodes neither edit, the first decodes one, and the second
decodes both. This provides rollback by reopening the prior
weights. The interpreter, fitter, two slots, failure test, grammar
and constancy criterion came from the designer. The method
chooses among them. It has yet to invent that criterion.

## Frozen tests

The procedure was frozen at `b8397707`. [Questions](probes.holo)
and [conditional decisions](choices.holo) were committed at
`d71dc9f0` before independent scoring. Rank five is a previous
tree size with fresh tasks and a fresh device. Rank six is an
extrapolation within this same geometry. All ordinary arms
receive two slots after zero and parity checks and at most r
product terms per slot. Three-input products cost an extra
literal. The three-question parent is a reference beyond this
allowance. Each cell below gives fully recovered origins, then
the number of safe decisions on the twelve tasks. Partial arms
only release actions optimal for every remaining possibility.

| Procedure | 1,024 origins, 12,288 decisions | 4,096 origins, 49,152 decisions |
|---|---:|---:|
| Parent cut to two | 0 / 3,072 | 0 / 8,192 |
| First edit alone | 0 / 6,144 | 2,048 / 36,864 |
| Second edit | 1,024 / 12,288 | 4,096 / 49,152 |
| Same first question, quadratic continuation | 0 / 3,072 | 0 / 8,192 |
| All terms available immediately | 512 / 9,728 | 2,048 / 38,912 |
| Freeze the second question on the first branch | 64 / 2,880 | 128 / 10,368 |
| Seeded random questions | 0 / 2,112 | 0 / 8,576 |
| Analytic conditional control | 1,024 / 12,288 | 4,096 / 49,152 |
| Parent at three | 1,024 / 12,288 | 4,096 / 49,152 |

The census covers every origin and every possible shift for
each task. No incorrect prices or unjustified abstentions
occurred in the conditional arms. Every exchanged-axis control
was rejected before any release. The full parent uses the
same ordering with the linear candidates omitted. Those
candidates can only invert fixed digits or preserve a balanced
digit in a quadratic sum, so they cannot improve a split.
The frozen second question is one control. Other fixed pairs
of nonlinear questions remain an open possibility.

## What the new questions do

Let x and y be the two r-bit coordinates and a and b the
unknown XOR translations. In layer i the two endpoints differ
in x_i. All lower bits of both words are zero before translation,
y_i is one, and higher bits vary freely. An aggregate excess
over the constant price charges four for every pair on which
the question changes. A full layer therefore contributes
4^(r-i). The [previous derivation](../discovering_a_cost_probe/DEPTH.md)
explains why quadratic questions lose information whenever
their differences are balanced. After two such questions at
least one additional direction remains hidden.

The first discovered question takes the XOR of x_i y_i across
all i. Each layer tells whether b_i is zero. After that bill
the system knows b. It uses the XOR of

    x_i AND x_(i+1) AND (y_i XOR (1 XOR b_i))

for i from 0 through r-2. In layer i, the last factor is zero
and suppresses the variation of the higher coordinate. In layer
i+1 that factor is one. Flipping the higher x bit now exposes
the lower bit a_i. Other layers do not flip either operand.
The layer charges occupy distinct base-four positions, so there
is no ambiguity among the lower x bits. Flipping the highest x
bit preserves the entire matching. Both origins remain in the
answer. The learned and analytic functions agree on every live
branch at both sizes. The designer anticipated the gate, as
disclosed before transfer. No question was handed to the search.

A single unweighted binary request has at most 342 or 1,366
possible prices against 512 or 2,048 required classes. Thus
two questions attain the minimum at both sizes for this channel
after the shared checks. This argument applies to the verified
layer structure. We have no general result saying the search
will always find this construction.

## Where the price goes

| Item | Rank five | Rank six |
|---|---:|---:|
| Active candidate comparisons | 29,623 | 128,765 |
| Candidate and origin combinations scored | 1,161,216 | 9,777,152 |
| Products rejected by constancy across searches | 9,600 | 35,200 |
| Comparisons for parent with three slots | 6,798 | 35,842 |
| Distinct requests for active versus full parent | 17 versus 3 | 33 versus 3 |
| Literals per origin for active versus full parent | 22 versus 18 | 27 versus 22 |
| Average purchases including shared checks | 1,414,972 | 22,437,180 |
| Average purchases for full parent including checks | 1,768,416 | 28,046,816 |
| Average saving on twelve jobs versus assuming origin zero | 242.29 | 391.07 |
| Minimum price for one full reading | 353,274 | 5,607,418 |
| Maximum possible saving across twelve jobs | 16,368 | 65,520 |

Development scored 13,600 and 45,228 candidate comparisons
at the two successive stages. Counts exclude compute used by
the real-valued fit and independent verification. The analytic
method evaluates no candidates. All arms have the reported
observation and term budgets. Search compute differs.

Each later bill is between a constant B and B plus four times
the number of pairs. Consequently no two placements can differ
by more than that width. The [accounting check](economy.json)
applies this to the total of twelve jobs. One extra reading
requires at least 259 or 1,027 jobs even at maximal savings,
and four readings require at least 1,036 or 4,108. These are
necessary conditions. Actual savings can be much smaller.

## Checks and limits

The [fast construction](fast_tree.py) reproduces every node
at ranks one through five. The [checker](audit_extension.py)
recomputes local replies on all eight inputs of every used
table, verifies the signed populations at every branch, then
uses bottom-up traversal for every requested price across all
origins. At rank six it audited 15,017 nodes. The rank-five
[software installation](device_check.py) checked all 2,048
signed cases before each decision. It exercised world zero
with both wirings on the translated menus, including 35 menus
for each diagnostic and three for the later action. Origin 101
left 101 and 117 possible. Shift 100 achieved 353,818 purchases
on the first job. The rank-six test used abstract partitions.
Borrowed registers were restored and checked on the measured
paths. Regression included 384 earlier trees, 144 controls,
15 outside tasks and the earlier signed and joint records.

FormalGen and Lean 4.35.0 checked [four revision statements](Revision.lean),
[the earlier width lemmas](../discovering_a_cost_probe/Width.lean)
and [the gate identities, digit step and cost bound](Economy.lean).
The kernel checks conditional mathematics. The measurements,
greedy search behavior and full layer argument are separate.
[Scores](scores.json) and the cost record preserve the proof
hashes and axiom lists. Replay the stages with `python -B run.py check`
in the Lab environment with single-threaded linear algebra.

## Next experiment

Can the reader use the price of a job it has already served
to reduce the cost of the next one? Give it no extra diagnostic
purchases. Separate correctness of service from a certificate of
the cheapest placement. Carry every remaining origin forward,
measure uncertainty as well as regret and compare against a
simple greedy policy and exact planning on small populations.
Keep these scored tasks out of learning.

carrier: catalytic_tape
geometry: unresolved translations of a decision tree after two aggregate diagnostics
tape-native loop: acquire replies on software decks and reverse borrowed registers with digest checks
repro: python -B run.py check
hardware dependency: none
