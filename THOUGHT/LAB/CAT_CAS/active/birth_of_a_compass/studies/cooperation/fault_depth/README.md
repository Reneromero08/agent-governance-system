# Nine replies are necessary and sufficient

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 bound the binary communication needed to correct one bad observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one faulty peer and unknown common drift on finite trays

The primary observer has two surviving explanations of its measurements.
They differ on its composition offset A, either 0 or 32 modulo 64.
**Nine binary replies suffice to recover A despite one arbitrary wrong
reply. Every deterministic strategy needs nine in the worst case.**
With reliable observers the [earlier optimum](../../instruments/composition_audit/README.md)
was five. The previous correction procedure guaranteed eleven.

The follow-up measures the price of requiring the drift as well.
Both minima in each row below are attained by a single strategy.

| Target under one error | Installed peers | Worst replies |
| --- | ---: | ---: |
| Composition bit | 93 | 9 |
| [Composition bit and drift](ADDRESS.md) | 108 | 10 |

The [installation proof](INSTALLATIONS.md) covers any number of errors.
The [full decision tree](adaptive.json) attains ten replies on the
smallest bank that makes full recovery possible.

The [next experiment](../../geometry/task_equivalence/README.md) learns when
different settings can use one command. It gives the exact installation
cost and shows [why two placements with 95 observers can need different
numbers of replies](../../geometry/task_equivalence/PLACEMENT.md).

This answers the [frozen question](PROTOCOL.md) at `239aa25d`. It assumes
31 possible common drifts d from -15 through 15, 93 registered copies,
private operands, independently selectable unknown permutations and
one use of each physical peer per trial. The controller receives only
bits. It chooses the next peer and predicate from the previous replies.
The objective counts returned bits. Local computation, calibration,
pulse words and the information sent in requests have separate costs.

## What the controller learns

At entry there are 62 possible settings (d,A). Maintain two sets, one
consistent with every reply and one that needs exactly one error.
When a reply arrives, keep agreeing settings in place, move disagreeing
clean settings into the second set and discard disagreeing settings
already there. Stop once both sets agree on A across all survivors.

For example, the first request goes to pivot -15. It returns one on
divisibility levels 1 through 5. It separates the two settings at
d = -15, and the remaining pairs divide into two groups. A single
report leaves both values of A viable at that pivot because the report
could be wrong. The next request depends on the full surviving family.
The controller can defer a repeat until that uncertainty actually matters.

The [constructor](synthesis.py) tries questions that balance the
remaining paired weight, then accounts for individual hypotheses.
Its pruning is heuristic. The [independent verifier](inspection.py)
scores all 62 settings against the entire history at each of 687
prefixes. Every one of the 344 leaves resolves A. At 179 leaves the
drift is still ambiguous, with two to four surviving values.

The [receipt](depth.json) contains the tree in `policy`. Each node
stores `[pivot, code, child_if_zero, child_if_one]`. Leaf 0 means A = 0
and leaf 1 means A = 32. The earlier primary interface expects a bit
for equality with zero, so it receives the complement.

## What can a peer see?

For a peer at t, put B = A+d. The seven possible levels are the
number of factors of two in B-t, capped at six, with level six for
zero modulo 64. A predicate is a seven-bit integer with bit j giving
the reply at level j. Equivalently the honest answer is one when
`code & gcd(64,B-t)` is nonzero.

The peer's registered origin z equals -t or 32-t modulo 64.
Its current single hits on the two inputs and the composed input
give commands i, j and s. For k = 1 the pair (i,j) on the composed
input tests whether z+B vanishes. For k = 2,4,8,16,32 repeat (i,j)
k times and append 65-k copies of s. This tests whether k(z+B)
vanishes by the earlier [multiple lemma](../../instruments/composition_audit/Composition.lean).
These comparisons are enough for any predicate. A reversed orientation
exchanges levels five and six. [The implementation](predicate.py)
selects a comparison tree minimizing the worst sum of comparison lengths
after hit scans. All scans and full words are charged.

Conversely, fix the same primary ambiguity for each d. At every peer
choose both private inputs equal to z. In coordinates relative to z the
inputs are zero and the composition offset is z+B. Write that offset
modulo 64 as an odd unit times the canonical representative of its
level (zero for level six). Multiply every command effect of a fixed
permutation by this unit. All input, pulse and composition expressions
then scale by that same unit. Every zero test is unchanged, as in
[transported and invisible](../../instruments/composition_audit/Composition.lean).
This choice is simultaneous for the 62 settings because private inputs
and post-training permutations are unconstrained across peers.
[The check](purchases.py) verifies all 5,766 local instances.

Consequently, on these worlds any deterministic binary reply at a
fixed prefix is a function of the level. Two primary alternatives can
get different honest answers only at the pivot d = t. All discrepancies
of opposite parity to t have level zero and give one common reply.
These are the only two geometric restrictions the lower bound needs.

## Why eight replies fail

For each drift that still permits both values of A count a pair.

| Pair | Meaning | Weight with h replies left |
| --- | --- | ---: |
| F | Both alternatives are clean | h+2 |
| M | One alternative already used the error | 2 |
| S | Both alternatives already used the error | 1 |

Ignore singletons for the lower bound. They can only make the task
harder. A successful leaf has no pairs left. If the honest answers of
a pair agree, its weight is conserved across the two children. In
particular, a clean pair goes to F in one and S in the other. If its
answers differ, F goes to M in each child and loses h-2 units in total.
A split M leaves S in one child. A split S disappears. Each of these
last two splits loses one unit. At most one pair can split per question.

The maximum tolerable weight is therefore bounded above by
`C(0)=0` and `C(h)=2 C(h-1)+max(1,h-2)`. The first nine bounds are
0, 1, 3, 7, 16, 35, 74, 153 and 312. The root weight of 310 looks
feasible at eight until we enforce parity.

1. Since 310 exceeds twice 153, the first question must split a pair.
   A child with `a` clean pairs has one mixed pair and 30-a spent pairs.
   Its weight is 8a+32. Both children must have exactly 15 clean pairs.
2. The opposite parity class moves together. It must have size 15,
   so the pivot belongs to the class of size 16. Follow the reply
   keeping the other 15 pairs clean. The 16 are now one M and 15 S.
3. The resulting weight is 152, greater than twice 74. A split of M
   or S saves only one, so a clean pair must split. This makes the
   16 travel together again. If b of the remaining 14 clean pairs go
   with them, the two weights are 7b+33 and 114-7b. Keeping both at
   most 74 would require b at most five and at least six.

A separate exhaustive calculation permits even the unused 32nd pivot
and considers questions up to complement. Of 1,303 distinct first
partitions, 32 survive the first weight check. Across 41,696 possible
second questions on the constrained branch, the smallest larger child
weight is **75**.

## Verification and limits

[Lower.lean](Lower.lean) proves the capacity bound and the parity
obstruction. [Reduction.lean](Reduction.lean) proves that every
successful threshold tree induces such a counting tree. Its
`nineNecessary` allows constant replies and unlimited copies.
[Upper.lean](Upper.lean) proves the correctness of the witness checker
for every error schedule with at most one inversion. [The runner](experiment.py)
inlines the three files and emits the constructed tree and
`nineSuffice` for FormalGen and Lean 4.35.0. The kernel checks the
witness by reduction. All 27 theorems pass the dependency audit.
The translation to the physical pulse model uses the previous algebra,
the argument above and separate executable tests.

| Check | Result |
| --- | ---: |
| No fault and each of 93 possible faulty copies at 62 settings | 5,828/5,828 correct |
| Distinct clean and single-flip pulse trials | 553/553 correct |
| Pulses for those trials | 302,514 ordinary and 747,581 composed |
| Returned bits for those trials | 4,663 |
| Disputed primary cases times 31 drifts | 17,856 |
| Primary replays using each compatible measured reply path | 159,264/159,264 exact |
| Deliberate two-error paths, outside the guarantee | 1,387/1,980 wrong |

Of the 5,828 assignments, 491 flip a contacted peer. The pulse
simulation realizes each such flip by an actual offset change. The
remaining assignments follow the 62 clean paths. The joint replays
reuse the measured paths. They do not represent independent new trials.
All 912 original primary cases reproduced their earlier digest.
Registration repeated 93 tape loans and 17,354 pulses. The primary
replay repeated 3,528 tape loans. Both restoration receipts matched.

On the same 62 clean banks the prior strategy used 620 replies and
113,094 pulses. The nine-reply tree used 491 replies and 107,281 pulses.
Its composed-input component increased from 73,183 to 75,361. These
pulse totals are measurements at the declared seeds. Only the worst
returned-bit count has been optimized and proved.

Run both commands here in the Lab environment with NumPy, FormalGen,
Lean 4.35.0 and the managed disk-backed scratch settings.

```sh
python3 -B experiment.py --check
python3 -B -m unittest -v test_depth
```

The tests include all 126 nonconstant predicates at every residue and
orientation, a damaged tree, an illegal fourth copy, a nonbinary message
and a concrete two-error failure. The [full recovery comparison](ADDRESS.md)
includes its own replay instructions.

carrier: catalytic_tape
geometry: adaptive binary questions about cyclic measurements under one error
tape-native loop: borrow, disturb, extract, restore, calibrate, compose, compare, replay
repro: python3 -B experiment.py --check
hardware dependency: none
