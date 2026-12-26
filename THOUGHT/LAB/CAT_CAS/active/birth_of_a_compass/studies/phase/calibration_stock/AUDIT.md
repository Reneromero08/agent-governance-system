# Verification of the inventory bounds

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 trade reliable calibration for installed copies while leaving the wiring hidden
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration

[Report](README.md) - [Registered comparison](PROTOCOL.md) -
[Machine record](results.json) - [Kernel audit](proof.json)

## Decision model

A private pair is visible as two distinct letters only at its own
family. Every other receiver sees one external letter for both
settings. The frequency of that letter is the size of the smallest
subtree containing both families. Sizes count settings in one sibling
branch. At eight families the possibilities are 2, 4 and 8. At sixteen
they also include 16. In the programs the two private names are 0 and 1.
External frequency 2^h gets letter h+1.

Calibration takes place before purchase. A test addresses two different
families and asks a binary predicate of their external frequency.
Deployment is deterministic, can branch after each reply and can stop
early. At most f single-use copies invert their replies. These are
adversarial choices. An inversion schedule by step and marks on named
copies are interchangeable for the correctness and equality guarantees
by following a reference path, as in the
[earlier proof](../../cooperation/wiring_invariance/AUDIT.md).

The [constructor](stock_model.py) receives sets of possible letters,
one per ordered pair of families. [Independent replay](replay_stock.py)
rebuilds the sets from fresh local instruments, including the two private
markers. Each query branches on the union of possible honest replies
for each label. This is exact when wiring can switch at each reply.
For identical transcripts we additionally require just one path for
each label. No sample weighting is involved.

## The inventory rule at eight

A family needs at least 2f+1 copies to distinguish its private pair.
Call a family at that bound **low**. Two distinct families conflict
when their supports intersect at every receiver outside the pair.
[The previous theorem](../../cooperation/wiring_invariance/Switching.lean) excludes
two low families in conflict, even for an adaptive controller, because
the adversary can assemble agreeing exterior letters one receiver at a
time. Thus every family above base stock is part of a vertex cover.
The code stores the complementary relation, the pairs with an outside
separator, in `links`.

There can be at most four low families since each wiring contains four
disjoint sibling pairs. For sufficiency, first take f = 0 and choose
a set L of low families with no conflict. Buy one copy at each member
and two everywhere else.

1. Ask each family outside L whether its own letter is private. On a
   yes, use the second copy there to return the private choice.
2. When all say no, every receiver has one remaining copy. At a chosen
   receiver split the surviving external families into two nonempty
   groups by a binary predicate. All possible letters for any one
   external family must give the same answer. If the receiver itself
   is still possible, route its two private choices to opposite sides.
3. Continue on each side. The number of possible families strictly
   decreases. At a single family use its remaining copy if both
   private choices are possible. A receiver used during the split
   already separated its private choices.

The construction has a bound of eight replies. Existence of appropriate
splits for every allowed L on this panel is the finite part of the proof.
A failure of this particular constructor would not prove impossibility.

### Why exhaustive coverage is feasible

Relabel L to the first r names. Take a low pair i,j. Their supports at
a successful outside receiver are disjoint nonempty subsets of three
external letters. At least one support is a singleton. Choose its side,
letter and receiver. The set of all wirings giving that letter to the
chosen side and a different letter to the other contains the entire
candidate set of wirings. There are at most 2 times 3 times 6 such sets
per pair.

Start with all 315 wirings. At each low pair, intersect the current sets
with all its alternatives. Discard empty results and subsets already
contained in another result. This is sound since intersection preserves
inclusion. Conversely, every final set has explicit witnesses for
every pair. Thus every feasible set is a subset of a retained maximal
one. A successful program remains valid when restricted to a subset.
Any four or fewer named families can be moved to the first r addresses
by permuting family names. If there are no low families one may leave
an extra copy unused.

[Two enumerations](envelopes.py) agree exactly on the maximal sets.
The first uses singleton predicates and integer bit masks. The second
uses actual chart values, all six nonconstant masks on external letters,
ordinary sets and the opposite ordering of constraints.

| Low families | Maximal sets | Number of wirings per set |
| ---: | ---: | --- |
| 1 | 1 | 315 |
| 2 | 36 | 45, 75, 90 |
| 3 | 510 | 9, 12, 15 |
| 4 | 480 | 2, 3 |

All 1,027 programs passed switching and equality checks. The sets
overlap. Adding their sizes would count some wirings many times.

### Finding the calibration thresholds

[prices.py](prices.py) constructs trees reaching two, three and four
low families in at most three, six and nine answers. Each leaf is
scored from scratch. The nine-answer upper bound reuses the prior
repair. At zero answers the entire set permits exactly one low family.

For the lower bounds a losing node must have no immediate legal
purchase, and every informative question must have a losing child.
At most three possible external sizes means every such question is
an equality or its complement. The verifier uses the charts to check
all candidates for the low set and both branches of each useful test
as needed. It validates the permutations used to reuse earlier
failures and reconstructs the entire set by intersecting the proposed
cell constraints. Only calibration paths have this closure guarantee.
The four-low case reruns the [earlier verifier](../../cooperation/wiring_invariance/mobile.py),
including its independent check of the top-split shortcut.

| Required low families | Excluded budget | Losing nodes | Questions checked |
| ---: | ---: | ---: | ---: |
| 2 | 2 | 4 | 333 |
| 3 | 5 | 492 | 38,152 |
| 4 | 8 | 3,503 | 252,455 |

For the old placements, the original Rust search is recompiled from
pinned source, and a replay must match its earlier program digest.
If changes can only add copies, the low set must be a subset of the old
one. With relocation any low set is allowed. Search largest sets first,
then prefer the one moving fewest old extras.

## Adding faults

For each tolerated fault add one marker per setting. A marker asks its
own receiver whether the observed letter equals its particular private
name. Every layer has exactly one honest positive. Let D(x) be the
distance between the received marker string and the ideal string for
label x. Different ideal strings are 2f bits apart. If a label has
D(x) below f, no other one has D at most f. Otherwise all f errors
occurred in the marker replies. The noiseless policy can finish.

The layers cost 2f per family. They are invariant across every wiring.
The [earlier arithmetic proof](../../cooperation/wiring_invariance/Switching.lean)
checks the budget for the fallback. For one error the replay explicitly
tests no fault and every named copy, including copies unused on a run.
It counts marker histories and the checked fallback paths separately
before composing their counts. The [tests](test_stock.py) also simulate
individual named faults from physical rows in selected panels.

## Exploratory 16-family separation

[Sixteen.lean](Sixteen.lean) defines a wiring as a permutation satisfying
the six specified answers. A question asks whether the external letter
has size 2 or 8. Six concrete permutations satisfy all the answers and
force the lower bounds. The kernel checks injectivity, answers, every
required outside overlap, and the common intermediate family at each
receiver. Any policy working for the full set must work on these six.

The graph of pairs **with** an outside separator consists of the
triangles (0,1,2) and (3,4,5), plus ten isolated vertices. This permits
at most three low families for switching. To attain three, the low set
must equal one whole triangle.

At each receiver, the other members of either triangle have a common
intermediate member whose letter set intersects each of theirs. An
invariant test must be constant across possible wirings for every live
setting. Intersection then forces the same exterior bit across all
those members. This persists even though a different intermediate
member may be needed at a different receiver.

[Inventory.lean](Inventory.lean) makes the argument adaptive. Give each
private alternative one plus its remaining error budget, or zero after
elimination. In a reference wiring, each low family's two values start
with a sum strictly above its unused copies. At every question give the
common exterior bit. At the queried family the earlier preservation
lemma keeps the strict inequality. At every other member the bit is
honest. The uniformity premise passes to the chosen child by prefixing
its inversion schedule. Hence each triangle member retains at least one
live label when the controller tries to stop. Correct recovery cannot
then name a unique family. This rules out three low families under
equality. The proof uses all possible questions, including questions
outside the triangle.

For the matching switching upper bound take low families 0, 1 and 2.
After excluding the others, observer 3 separates 0 and 1. Leave 2
possible on either branch. Another observer separates the remaining
pair. The final private bit finishes. For equality take only 0 and 1
at base stock. An additional calibration answer about 2 at observer 3
also makes the three-family strategy invariant. The program verifies
both conditional populations afresh. Neither allows four low families.

[The enumerator](sixteen.py) fixes the address of family 0 at zero
by XOR translation and enumerates the remaining five named addresses
without replacement. The ten other families can occupy the remaining
leaves in any order. Multiply by 16 and by 10 factorial, then divide by
2^15, the number of independent branch swaps. For each population an
independent sampler supplies a complete address assignment witnessing
every permitted letter in every cell. It computes distances by common
binary prefixes. Replay requires its pooled letters to match the exact
enumeration. The sample supplies witnesses only. No frequency estimate
is used. The 9,015,300 count is for distinct wirings, not the number of
sampled programs or explicitly replayed trajectories.

### Repeated blocks

Use m disjoint 16-family blocks with known membership under a known
upper hierarchy. For a perfect tree take m a power of two. Each block
independently satisfies the same six answers. Any outside receiver
sees a single identical letter for all members of the block. This
preserves the conflict and intermediate-member conditions. The local
lower bounds therefore add over disjoint blocks. The kernel checks
the summation step.

For an upper bound, run the private tests on every family with a spare.
If these all fail, receiver 6 in each of the first m-1 blocks has one
copy left to test membership in its own block by external size at most
16. It is outside the local three witnesses. Finish inside the chosen
block. The noiseless reply bounds are 14m+2 for switching and 15m+1
for equality. Adding the same f marker layers costs 32mf copies and
replies. The inventories are m(32f+29) and m(32f+30). Programs for
one and two blocks were replayed. The extension to arbitrary m uses
the argument above.

## Reproduce

Use the managed disk-backed Scratch environment, NumPy, rustc,
Lean 4.35.0 and FormalGen. Run in this directory.

```sh
python3 -B experiment.py --check
python3 -B proof.py --check
python3 -B -m unittest -v test_stock
```

The previous policy, fresh instrument charts and constructed programs
use the catalytic tape. There were 2,388 restored loans with a separate
registration receipt. Search, verification and Lean run in ordinary
host memory. [proof.py](proof.py) checks the 25 imported declarations
and 25 new declarations and rejects unexpected axioms. The kernel
certifies lower bounds for the 16-family example. The executable upper
bounds, the calibration search and maximal-set enumeration are separate.

In [results.json](results.json) each calibration row lists depth,
one-fault stock, remaining wiring count and number of such endpoints.
The sixteen-family example records each full witness as 16 hexadecimal
bytes in family order. The Lean proof uses a separate compact encoding
with the least significant digit first.

carrier: catalytic_tape
geometry: external letter supports, installed copies and calibration costs
tape-native loop: borrow, disturb, extract, restore, calibrate, place, verify and replay
repro: python3 -B experiment.py --check
hardware dependency: none
